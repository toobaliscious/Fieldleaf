import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
MANIFEST = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\split_manifest_seed42.json")
OUT_ROOT = Path(r"H:\FieldLeaf_FYP\outputs\local_runs")

def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class LeafDataset(Dataset):
    def __init__(self, recs, class_to_idx, tf, stress_mode="clean"):
        self.recs = recs
        self.class_to_idx = class_to_idx
        self.tf = tf
        self.stress_mode = stress_mode

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        with Image.open(RAW_DIR / r["rel_path"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        img = img.resize((224, 224), Image.Resampling.BILINEAR)
        if self.stress_mode == "brightness_low":
            img = ImageEnhance.Brightness(img).enhance(0.55)
        elif self.stress_mode == "brightness_high":
            img = ImageEnhance.Brightness(img).enhance(1.45)
        return self.tf(img), self.class_to_idx[r["class"]]

def eval_loader(model, loader, classes):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            preds = model(x).argmax(dim=1).numpy().tolist()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(preds)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_c, r_c, f_c, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0)
    sp_idx = classes.index("Spinach") if "Spinach" in classes else -1
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f_m),
        "spinach_p": float(p_c[sp_idx]) if sp_idx >= 0 else 0.0,
        "spinach_r": float(r_c[sp_idx]) if sp_idx >= 0 else 0.0,
        "spinach_f1": float(f_c[sp_idx]) if sp_idx >= 0 else 0.0,
        "cm": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["exp_a_ordinary_aug", "exp_b_illum_bg_aug"], default="exp_a_ordinary_aug")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    seed_all(SEED)
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recs = data["records"]
    classes = sorted({r["class"] for r in recs})
    c2i = {c: i for i, c in enumerate(classes)}

    splits = {k: [r for r in recs if r["split"] == k] for k in ("train", "val", "test")}
    groups = {k: {r["group_id"] for r in splits[k] if "group_id" in r} for k in splits}
    assert not (groups["train"] & groups["val"]) and not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"])

    norm_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    if args.exp == "exp_a_ordinary_aug":
        train_tf = transforms.Compose([transforms.RandomHorizontalFlip(), norm_tf])
    else:
        train_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05),
            norm_tf,
            transforms.RandomErasing(p=0.35, scale=(0.04, 0.22)),
        ])

    train_ld = DataLoader(LeafDataset(splits["train"], c2i, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_ld = DataLoader(LeafDataset(splits["val"], c2i, norm_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_clean_ld = DataLoader(LeafDataset(splits["test"], c2i, norm_tf, "clean"), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_low_ld = DataLoader(LeafDataset(splits["test"], c2i, norm_tf, "brightness_low"), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_high_ld = DataLoader(LeafDataset(splits["test"], c2i, norm_tf, "brightness_high"), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    run_dir = OUT_ROOT / f"{args.exp}_ep{args.epochs}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_f1, best_state = -1.0, None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_ld:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_m = eval_loader(model, val_ld, classes)
        print(f"[{args.exp}] ep={ep}/{args.epochs} loss={np.mean(losses):.4f} val_macro_f1={val_m['macro_f1']:.4f} spinach_f1={val_m['spinach_f1']:.4f}")
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, run_dir / "best_model.pt")

    clean_m = eval_loader(model, test_clean_ld, classes)
    low_m = eval_loader(model, test_low_ld, classes)
    high_m = eval_loader(model, test_high_ld, classes)
    out = {
        "exp": args.exp,
        "epochs": args.epochs,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_macro_f1": best_f1,
        "clean_test": clean_m,
        "stress_brightness_low": low_m,
        "stress_brightness_high": high_m,
        "delta_low_spinach_f1": low_m["spinach_f1"] - clean_m["spinach_f1"],
        "delta_high_spinach_f1": high_m["spinach_f1"] - clean_m["spinach_f1"],
    }
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("clean_test", "stress_brightness_low", "stress_brightness_high")}, indent=2))
    print("clean_test:", {k: v for k, v in clean_m.items() if k != "cm"})

if __name__ == "__main__":
    main()