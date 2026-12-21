"""Safe MobileNetV3-Small checkpoint and config loader."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.config import (
    BACKBONE_ARCH,
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    MODEL_ARTIFACTS,
    NUM_CLASSES,
    SCOPE_LABEL,
)


@dataclass(frozen=True)
class ModelLoadMetadata:
    """Audit-safe metadata returned alongside a checkpoint inspection or load."""

    experiment: str
    checkpoint_path: Path
    checkpoint_exists: bool
    checkpoint_bytes: Optional[int]
    config_path: Path
    config_exists: bool
    config_source: str  # "colab_export" | "pending_fallback_defaults"
    config_status: str  # "ok" | "missing_config_pending_export" | "invalid_config"
    classes: Tuple[str, ...]
    image_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    scope: str
    warnings: List[str] = field(default_factory=list)


def _resolve_paths(
    experiment: str,
    checkpoint_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> Tuple[Path, Path]:
    if experiment in MODEL_ARTIFACTS:
        default_ckpt = MODEL_ARTIFACTS[experiment]["checkpoint"]
        default_cfg = MODEL_ARTIFACTS[experiment]["config"]
    else:
        raise ValueError(
            f"Unknown experiment '{experiment}'. Expected one of: {sorted(MODEL_ARTIFACTS.keys())}"
        )
    return (
        Path(checkpoint_path) if checkpoint_path is not None else default_ckpt,
        Path(config_path) if config_path is not None else default_cfg,
    )


def inspect_model_artifacts(
    experiment: str,
    checkpoint_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> ModelLoadMetadata:
    """Inspect checkpoint and model_config.json without modifying or fabricating files.

    If `model_config.json` is missing (for example, `exp_b_illum_bg_aug` pending Colab export),
    records `config_status="missing_config_pending_export"` and uses canonical fallback defaults
    in memory only.
    """
    ckpt, cfg = _resolve_paths(experiment, checkpoint_path, config_path)
    ckpt_exists = ckpt.is_file()
    ckpt_bytes = ckpt.stat().st_size if ckpt_exists else None
    cfg_exists = cfg.is_file()
    warnings: List[str] = []

    if cfg_exists:
        try:
            raw: Dict[str, Any] = json.loads(cfg.read_text(encoding="utf-8"))
            classes = tuple(raw.get("classes", CLASSES))
            image_size = int(raw.get("image_size", IMAGE_SIZE))
            mean = tuple(float(v) for v in raw.get("mean", IMAGENET_MEAN))
            std = tuple(float(v) for v in raw.get("std", IMAGENET_STD))
            scope = str(raw.get("scope", SCOPE_LABEL))
            if classes != CLASSES:
                warnings.append(
                    f"Config class order differs from canonical config.CLASSES: {classes}"
                )
            return ModelLoadMetadata(
                experiment=experiment,
                checkpoint_path=ckpt,
                checkpoint_exists=ckpt_exists,
                checkpoint_bytes=ckpt_bytes,
                config_path=cfg,
                config_exists=True,
                config_source="colab_export",
                config_status="ok",
                classes=classes,
                image_size=image_size,
                mean=mean,  # type: ignore[arg-type]
                std=std,  # type: ignore[arg-type]
                scope=scope,
                warnings=warnings,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            warnings.append(f"Failed to parse model_config.json at {cfg}: {exc}")
            return ModelLoadMetadata(
                experiment=experiment,
                checkpoint_path=ckpt,
                checkpoint_exists=ckpt_exists,
                checkpoint_bytes=ckpt_bytes,
                config_path=cfg,
                config_exists=True,
                config_source="pending_fallback_defaults",
                config_status="invalid_config",
                classes=CLASSES,
                image_size=IMAGE_SIZE,
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                scope=SCOPE_LABEL,
                warnings=warnings,
            )

    warnings.append(
        f"model_config.json missing for '{experiment}' at {cfg}. "
        "Pending authentic Colab export; NOT fabricated on disk. "
        "Using in-memory canonical defaults for inspection/loading."
    )
    return ModelLoadMetadata(
        experiment=experiment,
        checkpoint_path=ckpt,
        checkpoint_exists=ckpt_exists,
        checkpoint_bytes=ckpt_bytes,
        config_path=cfg,
        config_exists=False,
        config_source="pending_fallback_defaults",
        config_status="missing_config_pending_export",
        classes=CLASSES,
        image_size=IMAGE_SIZE,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        scope=SCOPE_LABEL,
        warnings=warnings,
    )


def build_mobilenetv3_small(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Build an uninitialized MobileNetV3-Small classifier (no network downloads)."""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def load_mobilenetv3_checkpoint(
    experiment: str,
    device: str = "cpu",
    checkpoint_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    require_config: bool = False,
) -> Tuple[nn.Module, ModelLoadMetadata]:
    """Safely load a MobileNetV3-Small state_dict checkpoint in eval mode."""
    meta = inspect_model_artifacts(experiment, checkpoint_path, config_path)
    if not meta.checkpoint_exists:
        raise FileNotFoundError(
            f"Checkpoint not found for '{experiment}': {meta.checkpoint_path}"
        )
    if require_config and not meta.config_exists:
        raise FileNotFoundError(
            f"Required model_config.json missing for '{experiment}': {meta.config_path}"
        )

    map_location = torch.device(device)
    checkpoint_obj = torch.load(
        meta.checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        state_dict = checkpoint_obj["model_state_dict"]
    elif isinstance(checkpoint_obj, dict) and "state_dict" in checkpoint_obj:
        state_dict = checkpoint_obj["state_dict"]
    elif isinstance(checkpoint_obj, dict):
        state_dict = checkpoint_obj
    else:
        raise TypeError(
            f"Unsupported checkpoint payload type for {BACKBONE_ARCH}: {type(checkpoint_obj).__name__}"
        )

    if isinstance(checkpoint_obj, dict) and "classes" in checkpoint_obj:
        ckpt_classes = tuple(checkpoint_obj["classes"])
        if ckpt_classes != meta.classes:
            meta.warnings.append(
                f"Checkpoint embedded classes {ckpt_classes} differ from metadata classes {meta.classes}."
            )

    model = build_mobilenetv3_small(num_classes=len(meta.classes))
    model.load_state_dict(state_dict, strict=True)
    model.to(map_location)
    model.eval()
    return model, meta
