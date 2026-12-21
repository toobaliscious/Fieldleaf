"""Central configuration constants and paths for FieldLeaf FYP."""

from pathlib import Path
from typing import Dict, Tuple

# Fixed project root and preserved artifact locations
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "Dataset"
EXTRACTED_RAW_DIR: Path = DATASET_DIR / "Extracted_RAW"
AUDITS_DIR: Path = DATASET_DIR / "Audits"
SPLIT_MANIFEST_SEED42: Path = AUDITS_DIR / "split_manifest_seed42.json"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
LOCAL_RUNS_DIR: Path = OUTPUTS_DIR / "local_runs"

EXP_A_NAME: str = "exp_a_ordinary_aug"
EXP_B_NAME: str = "exp_b_illum_bg_aug"

MODEL_ARTIFACTS: Dict[str, Dict[str, Path]] = {
    EXP_A_NAME: {
        "dir": MODELS_DIR / EXP_A_NAME,
        "checkpoint": MODELS_DIR / EXP_A_NAME / "best_model.pt",
        "config": MODELS_DIR / EXP_A_NAME / "model_config.json",
    },
    EXP_B_NAME: {
        "dir": MODELS_DIR / EXP_B_NAME,
        "checkpoint": MODELS_DIR / EXP_B_NAME / "best_model.pt",
        "config": MODELS_DIR / EXP_B_NAME / "model_config.json",
    },
}

# Fixed 5-class order (alphabetical, matching split manifest and Exp A model_config.json)
CLASSES: Tuple[str, ...] = (
    "Purslane",
    "Radish Leaves",
    "Red Amaranth",
    "Spinach",
    "Sweet Pumpkin Leaves",
)
NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASSES)}

# Standard MobileNetV3-Small preprocessing constants
IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
BACKBONE_ARCH: str = "mobilenet_v3_small"

# Explicit scope boundaries (species classification only)
SCOPE_LABEL: str = "species_classification_only_no_disease_or_edibility_claims"
SPECIES_CLASSIFICATION_ONLY: bool = True
DISEASE_DETECTION_SUPPORTED: bool = False
EDIBILITY_CLAIMS_SUPPORTED: bool = False
