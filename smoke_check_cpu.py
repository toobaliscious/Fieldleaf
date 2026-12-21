import json
import time
from pathlib import Path
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
MANIFEST = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\split_manifest_seed42.json")
IMAGE_SIZE = 224

data = json.loads(MANIFEST.read_text(encoding="utf-8"))
records = data["records"]
classes = sorted({r["class"] for r in records})
class_to_idx = {c: i for i, c in enumerate(classes)}

class LeafSmokeDataset(Dataset):
    def __init__(self, recs, tf):
        self.recs = recs
        self.tf = tf
    def __len__(self):
        return len(self.recs)
    def __getitem__(self, idx):
        r = self.recs[idx]
        with Image.open(RAW_DIR / r["rel_path"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        return self.tf(img), class_to_idx[r["class"]]

tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

train_recs = [r for r in records if r["split"] == "train"]
val_recs = [r for r in records if r["split"] == "val"]

train_loader = DataLoader(LeafSmokeDataset(train_recs, tf), batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(LeafSmokeDataset(val_recs, tf), batch_size=16, shuffle=False, num_workers=0)

device = torch.device("cpu")
model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

t0 = time.time()
model.train()
x, y = next(iter(train_loader))
optimizer.zero_grad()
logits = model(x)
loss = criterion(logits, y)
loss.backward()
optimizer.step()
print(f"Smoke train step OK | loss={loss.item():.4f} | batch={tuple(x.shape)} | dt={time.time()-t0:.2f}s")

model.eval()
correct, total = 0, 0
with torch.no_grad():
    for vx, vy in val_loader:
        preds = model(vx).argmax(dim=1)
        correct += (preds == vy).sum().item()
        total += vy.numel()
print(f"Val forward pass OK | raw_acc={correct/total:.4f} ({correct}/{total}) | classes={classes}")