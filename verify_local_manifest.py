import json
from pathlib import Path

RAW_DIR = Path(r"H:\FieldLeaf_FYP\Dataset\Extracted_RAW")
MANIFEST = Path(r"H:\FieldLeaf_FYP\Dataset\Audits\split_manifest_seed42.json")

data = json.loads(MANIFEST.read_text(encoding="utf-8"))
records = data["records"]

missing = [r["rel_path"] for r in records if not (RAW_DIR / r["rel_path"]).exists()]
by_split = {"train": [], "val": [], "test": []}
for r in records:
    by_split[r["split"]].append(r)

def overlap(field):
    s = {k: {r[field] for r in by_split[k] if field in r} for k in by_split}
    return {
        "train_val": len(s["train"] & s["val"]),
        "train_test": len(s["train"] & s["test"]),
        "val_test": len(s["val"] & s["test"]),
    }

print("Total records :", len(records))
print("Split counts  :", {k: len(v) for k, v in by_split.items()})
print("Missing files :", len(missing), missing[:5])
print("Group overlap :", overlap("group_id"))
print("SHA overlap   :", overlap("sha256"))
print("dHash overlap :", overlap("dhash"))