from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import zipfile

ZIP_PATH = Path(r"H:\FieldLeaf_FYP\Dataset\Original\AgroWinterLeaf-BD A curated field image dataset of.zip")
OUT_RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
AUDIT_JSON = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\raw_extraction_manifest.json")

EXPECTED = {
    "Purslane": 231,
    "Radish Leaves": 186,
    "Red Amaranth": 337,
    "Spinach": 342,
    "Sweet Pumpkin Leaves": 248,
}

assert ZIP_PATH.exists(), f"Missing ZIP: {ZIP_PATH}"
free_gb = shutil.disk_usage("H:\\").free / (1024 ** 3)
print(f"H: free space before extraction: {free_gb:.2f} GB")

OUT_RAW_DIR.mkdir(parents=True, exist_ok=True)
extracted_counts = Counter()
skipped_non_raw = 0
errors = []

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
        # Expect: <root>/RAW DATA/<Class>/<file.jpg>
        raw_idx = next((i for i, p in enumerate(parts) if p.strip().upper() == "RAW DATA"), None)
        if raw_idx is None or raw_idx + 2 >= len(parts):
            skipped_non_raw += 1
            continue

        raw_cls = parts[raw_idx + 1].strip()
        fname = parts[-1]
        dest_dir = OUT_RAW_DIR / raw_cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / fname

        try:
            with zf.open(info, "r") as src, open(dest_file, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted_counts[raw_cls] += 1
        except Exception as exc:
            errors.append({"member": info.filename, "error": str(exc)})

print("\n=== Extracted RAW DATA Counts ===")
total_extracted = 0
for cls_name, exp_cnt in EXPECTED.items():
    got_cnt = extracted_counts.get(cls_name, 0)
    total_extracted += got_cnt
    print(f"  {cls_name:22s}: extracted={got_cnt:3d} | expected={exp_cnt:3d} | diff={got_cnt - exp_cnt:+d}")
print(f"  {'TOTAL':22s}: extracted={total_extracted:4d} | expected={sum(EXPECTED.values()):4d}")
print(f"Skipped non-RAW entries : {skipped_non_raw}")
print(f"Extraction errors       : {len(errors)}")

AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
AUDIT_JSON.write_text(json.dumps({
    "timestamp_local": datetime.now().isoformat(timespec="seconds"),
    "source_zip": str(ZIP_PATH),
    "output_raw_dir": str(OUT_RAW_DIR),
    "extracted_counts": dict(extracted_counts),
    "expected_counts": EXPECTED,
    "skipped_non_raw": skipped_non_raw,
    "errors": errors,
}, indent=2), encoding="utf-8")
print(f"Saved manifest: {AUDIT_JSON}")