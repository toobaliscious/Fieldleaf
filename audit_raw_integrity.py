from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
OUT_JSON = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\raw_integrity_audit.json")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

def dhash(img: Image.Image, size: int = 8) -> str:
    g = ImageOps.exif_transpose(img).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = list(g.getdata())
    bits = []
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        bits.extend("1" if row[c] > row[c + 1] else "0" for c in range(size))
    return f"{int(''.join(bits), 2):0{(size*size)//4}x}"

records = []
corrupt = []
class_counts = Counter()
sizes = Counter()
sha_groups = defaultdict(list)
dhash_groups = defaultdict(list)

for cls_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
    for fp in sorted(cls_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in IMG_EXTS:
            continue
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        try:
            with Image.open(fp) as im:
                im.verify()
            with Image.open(fp) as im:
                w, h = im.size
                mode = im.mode
                ph = dhash(im)
            class_counts[cls_dir.name] += 1
            sizes[f"{w}x{h}"] += 1
            sha_groups[sha].append(str(fp))
            dhash_groups[ph].append(str(fp))
            records.append({"class": cls_dir.name, "file": fp.name, "w": w, "h": h, "mode": mode, "sha256": sha[:16], "dhash": ph})
        except Exception as e:
            corrupt.append({"path": str(fp), "error": str(e)})

exact_dups = {k: v for k, v in sha_groups.items() if len(v) > 1}
near_dups = {k: v for k, v in dhash_groups.items() if len(v) > 1}

summary = {
    "timestamp_local": datetime.now().isoformat(timespec="seconds"),
    "valid_images": len(records),
    "corrupt_count": len(corrupt),
    "class_counts": dict(class_counts),
    "top_resolutions": dict(sizes.most_common(10)),
    "exact_duplicate_groups": len(exact_dups),
    "exact_duplicate_extra_files": sum(len(v) - 1 for v in exact_dups.values()),
    "near_duplicate_dhash_groups": len(near_dups),
    "near_duplicate_extra_files": sum(len(v) - 1 for v in near_dups.values()),
    "corrupt_samples": corrupt[:20],
}

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))