from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import zipfile
from PIL import Image, ImageOps

RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
OUT_MANIFEST = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\split_manifest_seed42.json")
OUT_COLAB_ZIP = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\raw_1344_for_colab.zip")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42

def dhash(img: Image.Image, size: int = 8) -> str:
    g = ImageOps.exif_transpose(img).convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = list(g.get_flattened_data() if hasattr(g, "get_flattened_data") else g.getdata())
    bits = []
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        bits.extend("1" if row[c] > row[c + 1] else "0" for c in range(size))
    return f"{int(''.join(bits), 2):0{(size*size)//4}x}"

items = []
sha_to_idx = defaultdict(list)
dhash_to_idx = defaultdict(list)

for cls_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
    for fp in sorted(cls_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in IMG_EXTS:
            continue
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        with Image.open(fp) as im:
            w, h = im.size
            dh = dhash(im)
        idx = len(items)
        items.append({
            "rel_path": f"{cls_dir.name}/{fp.name}",
            "class": cls_dir.name,
            "width": w,
            "height": h,
            "sha256": sha,
            "dhash": dh,
        })
        sha_to_idx[sha].append(idx)
        dhash_to_idx[dh].append(idx)

# Union-Find for group-aware leakage prevention
parent = list(range(len(items)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for group in list(sha_to_idx.values()) + list(dhash_to_idx.values()):
    for i in range(1, len(group)):
        union(group[0], group[i])

groups = defaultdict(list)
for i, it in enumerate(items):
    gid = f"grp_{find(i):04d}"
    it["group_id"] = gid
    it["is_exact_dup"] = len(sha_to_idx[it["sha256"]]) > 1
    it["is_near_dup"] = len(dhash_to_idx[it["dhash"]]) > 1
    groups[gid].append(i)

# Stratified group assignment (70 / 15 / 15)
rng = random.Random(SEED)
by_class_groups = defaultdict(list)
for gid, idxs in groups.items():
    cls_counts = Counter(items[i]["class"] for i in idxs)
    main_cls = cls_counts.most_common(1)[0][0]
    by_class_groups[main_cls].append((gid, idxs))

split_of_group = {}
for cls_name, g_list in sorted(by_class_groups.items()):
    rng.shuffle(g_list)
    n = len(g_list)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    for i, (gid, _) in enumerate(g_list):
        if i < n_train:
            split_of_group[gid] = "train"
        elif i < n_train + n_val:
            split_of_group[gid] = "val"
        else:
            split_of_group[gid] = "test"

for it in items:
    it["split"] = split_of_group[it["group_id"]]

# Leakage assertions
split_shas = {s: {x["sha256"] for x in items if x["split"] == s} for s in ("train", "val", "test")}
split_dhashes = {s: {x["dhash"] for x in items if x["split"] == s} for s in ("train", "val", "test")}
split_groups = {s: {x["group_id"] for x in items if x["split"] == s} for s in ("train", "val", "test")}
assert not (split_shas["train"] & split_shas["val"]) and not (split_shas["train"] & split_shas["test"]) and not (split_shas["val"] & split_shas["test"])
assert not (split_dhashes["train"] & split_dhashes["val"]) and not (split_dhashes["train"] & split_dhashes["test"]) and not (split_dhashes["val"] & split_dhashes["test"])
assert not (split_groups["train"] & split_groups["val"]) and not (split_groups["train"] & split_groups["test"]) and not (split_groups["val"] & split_groups["test"])

manifest = {
    "seed": SEED,
    "created_local": datetime.now().isoformat(timespec="seconds"),
    "total_images": len(items),
    "split_counts": dict(Counter(x["split"] for x in items)),
    "class_split_counts": {
        c: dict(Counter(x["split"] for x in items if x["class"] == c))
        for c in sorted({x["class"] for x in items})
    },
    "exact_dup_files": sum(1 for x in items if x["is_exact_dup"]),
    "near_dup_files": sum(1 for x in items if x["is_near_dup"]),
    "records": items,
}
OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# Create compact Colab upload bundle (RAW_DATA + manifest only)
with zipfile.ZipFile(OUT_COLAB_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(OUT_MANIFEST, arcname="split_manifest_seed42.json")
    for it in items:
        src = RAW_DIR / it["rel_path"]
        zf.write(src, arcname=f"RAW_DATA/{it['rel_path']}")

print(json.dumps({
    "total_images": manifest["total_images"],
    "split_counts": manifest["split_counts"],
    "class_split_counts": manifest["class_split_counts"],
    "exact_dup_files": manifest["exact_dup_files"],
    "near_dup_files": manifest["near_dup_files"],
    "manifest_path": str(OUT_MANIFEST),
    "colab_zip_gb": round(OUT_COLAB_ZIP.stat().st_size / (1024**3), 2),
}, indent=2))