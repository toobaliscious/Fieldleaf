"""External evaluation and shortcut-probe harness for untouched Exp A and Exp B (PHASE 12).

Evaluates `Dataset/External_Eval/manifest.json` without modifying existing checkpoints
or training data. Reports SHA-256 and dHash overlap checks against
`Dataset/Audits/split_manifest_seed42.json`, per-class metrics, Spinach F1,
background-shortcut probes (`full_frame`, `center_crop_50`, `border_only_bg`),
and OOD abstention rates.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.inference.ood import FeatureCentroidOODDetector
from src.inference.predictor import TorchMobileNetV3Predictor

DEFAULT_EXTERNAL_MANIFEST = config.DATASET_DIR / "External_Eval" / "manifest.json"
DEFAULT_OUTPUT_DIR = config.OUTPUTS_DIR / "external_eval"


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_dhash(img: Image.Image, size: int = 8) -> str:
    g = ImageOps.exif_transpose(img).convert("L").resize(
        (size + 1, size), Image.Resampling.BILINEAR
    )
    px = list(g.get_flattened_data() if hasattr(g, "get_flattened_data") else g.getdata())
    bits = []
    for r in range(size):
        row = px[r * (size + 1) : (r + 1) * (size + 1)]
        bits.extend("1" if row[c] > row[c + 1] else "0" for c in range(size))
    return f"{int(''.join(bits), 2):0{(size * size) // 4}x}"


def apply_probe_mode(img: Image.Image, mode: str) -> Image.Image:
    rgb = ImageOps.exif_transpose(img).convert("RGB").resize(
        (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    if mode == "full_frame":
        return rgb
    if mode == "center_crop_50":
        w, h = rgb.size
        return rgb.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)).resize(
            (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.Resampling.BILINEAR
        )
    if mode == "border_only_bg":
        arr = np.array(rgb).copy()
        arr[45:179, 45:179, :] = 128
        return Image.fromarray(arr)
    raise ValueError(f"Unknown probe mode: {mode}")


def load_known_hashes(split_manifest_path: Path = config.SPLIT_MANIFEST_SEED42) -> Tuple[set[str], set[str]]:
    if not split_manifest_path.is_file():
        return set(), set()
    data = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    shas = {r.get("sha256", "") for r in data.get("records", []) if r.get("sha256")}
    dhashes = {r.get("dhash", "") for r in data.get("records", []) if r.get("dhash")}
    return shas, dhashes


def evaluate_manifest(
    manifest_path: Path = DEFAULT_EXTERNAL_MANIFEST,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    experiments: Tuple[str, ...] = (config.EXP_A_NAME, config.EXP_B_NAME),
) -> Dict[str, Any]:
    """Run read-only evaluation on an external manifest JSON if present."""
    if not manifest_path.is_file():
        return {
            "status": "pending_external_manifest",
            "manifest_path": str(manifest_path),
            "message": (
                "Dataset/External_Eval/manifest.json is not yet present. "
                "Add verified external in-domain and OOD images with source/license metadata, "
                "then re-run scripts/eval_external.py."
            ),
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = manifest.get("records", [])
    base_dir = manifest_path.parent
    known_shas, known_dhashes = load_known_hashes()

    results: Dict[str, Any] = {
        "status": "ok",
        "manifest_path": str(manifest_path),
        "total_records": len(records),
        "leakage_checks": {"exact_sha_overlap": 0, "near_dhash_overlap": 0},
        "experiments": {},
    }

    # Precompute hashes and cache opened images
    prepared: List[Dict[str, Any]] = []
    for rec in records:
        rel = rec.get("rel_path", "")
        fp = base_dir / rel
        if not fp.is_file():
            continue
        sha = compute_sha256(fp)
        with Image.open(fp) as im:
            dh = compute_dhash(im)
            img_copy = ImageOps.exif_transpose(im).convert("RGB")
        if sha in known_shas:
            results["leakage_checks"]["exact_sha_overlap"] += 1
        if dh in known_dhashes:
            results["leakage_checks"]["near_dhash_overlap"] += 1
        prepared.append(
            {
                "rel_path": rel,
                "verified_class": rec.get("verified_class", ""),
                "is_ood": bool(rec.get("is_ood", rec.get("verified_class", "") not in config.CLASSES)),
                "source": rec.get("source", ""),
                "license": rec.get("license", ""),
                "sha256": sha,
                "dhash": dh,
                "image": img_copy,
            }
        )

    ood_detector = FeatureCentroidOODDetector()
    for exp_name in experiments:
        predictor = TorchMobileNetV3Predictor.from_experiment(
            exp_name, device="cpu", require_config=True, ood_detector=ood_detector
        )
        exp_out: Dict[str, Any] = {"modes": {}}
        for mode in ("full_frame", "center_crop_50", "border_only_bg"):
            y_true: List[int] = []
            y_pred: List[int] = []
            ood_total = 0
            ood_rejected = 0
            in_domain_total = 0
            in_domain_false_reject = 0
            per_image: List[Dict[str, Any]] = []

            for item in prepared:
                probe_img = apply_probe_mode(item["image"], mode)
                pred = predictor.predict_pil(probe_img)
                sorted_probs = sorted(pred.probabilities.items(), key=lambda kv: kv[1], reverse=True)
                margin = sorted_probs[0][1] - sorted_probs[1][1] if len(sorted_probs) >= 2 else sorted_probs[0][1]

                if item["is_ood"]:
                    ood_total += 1
                    if pred.is_ood:
                        ood_rejected += 1
                else:
                    in_domain_total += 1
                    if pred.is_ood:
                        in_domain_false_reject += 1
                    if item["verified_class"] in config.CLASS_TO_IDX:
                        y_true.append(config.CLASS_TO_IDX[item["verified_class"]])
                        y_pred.append(config.CLASS_TO_IDX[pred.predicted_class])

                per_image.append(
                    {
                        "rel_path": item["rel_path"],
                        "verified_class": item["verified_class"],
                        "is_ood_true": item["is_ood"],
                        "predicted_class": pred.predicted_class,
                        "display_label": pred.display_label,
                        "flagged_ood": pred.is_ood,
                        "ood_mode": pred.ood_mode,
                        "confidence": round(pred.confidence, 4),
                        "margin_top1_top2": round(margin, 4),
                        "energy_score": round(pred.energy_score, 4) if pred.energy_score is not None else None,
                        "probabilities": {k: round(v, 4) for k, v in pred.probabilities.items()},
                        "source": item["source"],
                        "license": item["license"],
                        "sha256": item["sha256"][:16],
                        "dhash": item["dhash"],
                        "correct": (not item["is_ood"]) and (pred.predicted_class == item["verified_class"]),
                    }
                )

            mode_summary: Dict[str, Any] = {
                "ood_total": ood_total,
                "ood_rejected": ood_rejected,
                "ood_rejection_rate": (ood_rejected / ood_total) if ood_total else None,
                "in_domain_total": in_domain_total,
                "in_domain_false_reject": in_domain_false_reject,
                "false_rejection_rate": (in_domain_false_reject / in_domain_total) if in_domain_total else None,
                "per_image": per_image,
            }
            if y_true:
                p_m, r_m, f_m, _ = precision_recall_fscore_support(
                    y_true, y_pred, average="macro", zero_division=0
                )
                p_c, r_c, f_c, _ = precision_recall_fscore_support(
                    y_true, y_pred, labels=list(range(config.NUM_CLASSES)), average=None, zero_division=0
                )
                sp_idx = config.CLASS_TO_IDX["Spinach"]
                mode_summary["metrics"] = {
                    "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
                    "macro_f1": round(float(f_m), 4),
                    "spinach_precision": round(float(p_c[sp_idx]), 4),
                    "spinach_recall": round(float(r_c[sp_idx]), 4),
                    "spinach_f1": round(float(f_c[sp_idx]), 4),
                    "per_class": {
                        cls_name: {
                            "precision": round(float(p_c[i]), 4),
                            "recall": round(float(r_c[i]), 4),
                            "f1": round(float(f_c[i]), 4),
                        }
                        for i, cls_name in enumerate(config.CLASSES)
                    },
                    "confusion_matrix": confusion_matrix(
                        y_true, y_pred, labels=list(range(config.NUM_CLASSES))
                    ).tolist(),
                }
            exp_out["modes"][mode] = mode_summary
        results["experiments"][exp_name] = exp_out

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "external_eval_report.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    report = evaluate_manifest()
    print(json.dumps({"status": report["status"], "manifest_path": report["manifest_path"]}, indent=2))
    if report.get("message"):
        print(report["message"])


if __name__ == "__main__":
    main()
