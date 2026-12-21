from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile

ZIP_PATH = Path(r"H:\FieldLeaf_FYP\Dataset\Original\AgroWinterLeaf-BD A curated field image dataset of.zip")
OUT_JSON = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\zip_class_audit.json")

PUBLISHED = {
    "purslane": 231,   # Portulaca oleracea
    "radish": 186,     # Raphanus sativus
    "amaranth": 337,   # Amaranthus tricolor
    "spinach": 342,    # Spinacia oleracea
    "pumpkin": 248,    # Cucurbita moschata
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

def norm_class(name: str) -> str:
    s = name.lower().replace("-", "_").replace(" ", "_")
    if "spinach" in s or "spinacia" in s:
        return "spinach"
    if "purslane" in s or "portulaca" in s:
        return "purslane"
    if "radish" in s or "raphanus" in s:
        return "radish"
    if "amaranth" in s or "amarnath" in s:
        return "amaranth"
    if "pumpkin" in s or "cucurbita" in s:
        return "pumpkin"
    return f"other:{name}"

folder_files = Counter()
folder_bytes = Counter()
ext_counts = Counter()
bucket_class_counts = defaultdict(Counter)
raw_folders_seen = Counter()

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    entries = [i for i in zf.infolist() if not i.is_dir()]
    for info in entries:
        parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
        ext = Path(info.filename).suffix.lower() or "<no_ext>"
        ext_counts[ext] += 1

        # Depth-3 folder key (e.g., <root>/RAW DATA/Spinach)
        fkey = "/".join(parts[:-1][:4]) if len(parts) > 1 else "<root>"
        folder_files[fkey] += 1
        folder_bytes[fkey] += info.file_size

        upper_parts = [p.upper().replace("_", " ") for p in parts]
        if any("RAW" in p for p in upper_parts):
            bucket = "RAW"
        elif any("RESIZED" in p for p in upper_parts):
            bucket = "RESIZED"
        elif any("AUGMENTED" in p for p in upper_parts):
            bucket = "AUGMENTED"
        else:
            bucket = "OTHER"

        # Infer class segment if present
        cls_seg = None
        for p in parts[1:-1]:
            pu = p.upper().replace("_", " ")
            if any(k in pu for k in ("RAW", "RESIZED", "AUGMENTED")):
                continue
            cls_seg = p
            break

        if bucket == "RAW" and cls_seg:
            raw_folders_seen[cls_seg] += 1
        if ext in IMG_EXTS and cls_seg:
            bucket_class_counts[bucket][norm_class(cls_seg)] += 1

print(f"Total file entries: {len(entries)}")
print("\n=== Extensions ===")
for ext, cnt in ext_counts.most_common():
    print(f"  {ext:10s}: {cnt}")

print("\n=== Folder File Counts & Uncompressed MB ===")
for fkey, cnt in sorted(folder_files.items()):
    mb = folder_bytes[fkey] / (1024 ** 2)
    print(f"  {fkey:68s} | {cnt:5d} files | {mb:8.1f} MB")

print("\n=== RAW Class Counts vs Published (1,344) ===")
raw_total = 0
for k, pub in PUBLISHED.items():
    obs = bucket_class_counts["RAW"].get(k, 0)
    raw_total += obs
    print(f"  {k:12s}: observed={obs:4d} | published={pub:4d} | diff={obs - pub:+d}")
print(f"  {'TOTAL':12s}: observed={raw_total:4d} | published={sum(PUBLISHED.values()):4d} | diff={raw_total - sum(PUBLISHED.values()):+d}")

for b in ("RESIZED", "AUGMENTED", "OTHER"):
    if bucket_class_counts[b]:
        print(f"\n=== {b} Image Counts ===")
        for k, cnt in sorted(bucket_class_counts[b].items()):
            print(f"  {k:18s}: {cnt}")

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps({
    "total_file_entries": len(entries),
    "extensions": dict(ext_counts),
    "raw_folders_seen": dict(raw_folders_seen),
    "bucket_class_counts": {k: dict(v) for k, v in bucket_class_counts.items()},
}, indent=2), encoding="utf-8")
print(f"\nSaved audit JSON: {OUT_JSON}")