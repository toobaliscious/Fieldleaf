"""Feature-centroid and energy/confidence OOD abstention detector (PHASE 12)."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from src.config import CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE

ABSTENTION_MESSAGE: str = (
    "Unable to identify reliably — this image may be outside FieldLeaf's supported classes."
)
ABSTENTION_LABEL: str = "Unpredicted / Outside Supported Classes"


@dataclass(frozen=True)
class OODConfig:
    """Configurable thresholds for open-set / OOD abstention.

    Note: Default values are uncalibrated heuristics until validated on an
    independent external in-domain + OOD evaluation set (e.g., mint, coriander,
    lettuce, Basella alba, and non-leaf photos).
    """

    min_confidence: float = 0.60
    max_energy: float = -1.5
    min_cosine_similarity: float = 0.55
    temperature: float = 1.0
    calibration_note: str = "uncalibrated_heuristic_until_external_ood_calibrated"


@dataclass(frozen=True)
class OODDecision:
    """Structured outcome from FeatureCentroidOODDetector.score()."""

    is_ood: bool
    reason: str
    mode: str  # "centroid_energy_confidence" | "energy_confidence_fallback" | "error_fallback"
    confidence: float
    energy: float
    max_cosine_similarity: Optional[float] = None
    message: str = ""
    warnings: List[str] = field(default_factory=list)


def build_ood_tensor(
    image_or_tensor: Union[Image.Image, torch.Tensor],
    image_size: int = IMAGE_SIZE,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Safely convert a PIL Image or tensor into a `(1, 3, H, W)` float32 tensor."""
    if isinstance(image_or_tensor, torch.Tensor):
        t = image_or_tensor.detach().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(
                f"Expected tensor shape (3, H, W) or (B, 3, H, W), got {tuple(t.shape)}"
            )
        return t

    if not isinstance(image_or_tensor, Image.Image):
        raise TypeError(
            f"Expected PIL.Image.Image or torch.Tensor, got {type(image_or_tensor).__name__}"
        )

    rgb = ImageOps.exif_transpose(image_or_tensor).convert("RGB")
    resized = rgb.resize((int(image_size), int(image_size)), Image.Resampling.BILINEAR)
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return tf(resized).unsqueeze(0)


def compute_energy_score(logits: torch.Tensor, temperature: float = 1.0) -> float:
    """Compute free-energy score `-T * logsumexp(logits / T)`. Lower = more in-distribution."""
    t = float(temperature)
    if t <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    vec = logits.detach().float().view(-1)
    if vec.numel() == 0 or not bool(torch.isfinite(vec).all()):
        return float("inf")
    return float((-t * torch.logsumexp(vec / t, dim=0)).item())


class FeatureCentroidOODDetector:
    """Open-set / OOD detector using class centroids + energy + confidence fallback.

    When class centroids are not yet fitted (JSON file absent or `fit_from_features`
    has not been run), safely operates in `"energy_confidence_fallback"` mode and
    explicitly reports that mode in every `OODDecision`.
    """

    def __init__(
        self,
        config: Optional[OODConfig] = None,
        classes: Sequence[str] = CLASSES,
        centroids: Optional[Dict[str, List[float]]] = None,
    ) -> None:
        self.config = config if config is not None else OODConfig()
        self.classes: Tuple[str, ...] = tuple(classes)
        self._centroids: Dict[str, torch.Tensor] = {}
        if centroids:
            for cls_name, vec in centroids.items():
                t = torch.tensor(vec, dtype=torch.float32)
                if t.numel() > 0 and bool(torch.isfinite(t).all()):
                    self._centroids[str(cls_name)] = F.normalize(t, dim=0)

    @property
    def has_centroids(self) -> bool:
        return len(self._centroids) > 0

    def fit_from_features(
        self,
        features: torch.Tensor,
        labels: Sequence[int],
        classes: Optional[Sequence[str]] = None,
    ) -> None:
        """Fit L2-normalized per-class feature centroids from penultimate embeddings."""
        cls_names = tuple(classes) if classes is not None else self.classes
        feats = features.detach().float().cpu()
        if feats.ndim != 2 or feats.shape[0] != len(labels):
            raise ValueError(
                f"Expected features shape (N, D) matching len(labels)={len(labels)}, got {tuple(feats.shape)}"
            )
        norm_feats = F.normalize(feats, dim=1)
        new_centroids: Dict[str, torch.Tensor] = {}
        label_tensor = torch.tensor(list(labels), dtype=torch.long)
        for idx, cls_name in enumerate(cls_names):
            mask = label_tensor == idx
            if bool(mask.any()):
                mean_vec = norm_feats[mask].mean(dim=0)
                new_centroids[cls_name] = F.normalize(mean_vec, dim=0)
        self.classes = cls_names
        self._centroids = new_centroids

    def save(self, path: Union[Path, str]) -> Path:
        """Save detector config and centroids safely as JSON (no pickle)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classes": list(self.classes),
            "config": {
                "min_confidence": self.config.min_confidence,
                "max_energy": self.config.max_energy,
                "min_cosine_similarity": self.config.min_cosine_similarity,
                "temperature": self.config.temperature,
                "calibration_note": self.config.calibration_note,
            },
            "centroids": {k: v.tolist() for k, v in self._centroids.items()},
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Union[Path, str]) -> "FeatureCentroidOODDetector":
        """Load a saved JSON centroid file (returns fallback detector if missing)."""
        target = Path(path)
        if not target.is_file():
            return cls()
        raw = json.loads(target.read_text(encoding="utf-8"))
        cfg_raw = raw.get("config", {})
        cfg = OODConfig(
            min_confidence=float(cfg_raw.get("min_confidence", 0.60)),
            max_energy=float(cfg_raw.get("max_energy", -1.5)),
            min_cosine_similarity=float(cfg_raw.get("min_cosine_similarity", 0.55)),
            temperature=float(cfg_raw.get("temperature", 1.0)),
            calibration_note=str(
                cfg_raw.get(
                    "calibration_note",
                    "uncalibrated_heuristic_until_external_ood_calibrated",
                )
            ),
        )
        return cls(
            config=cfg,
            classes=tuple(raw.get("classes", CLASSES)),
            centroids=raw.get("centroids", {}),
        )

    @staticmethod
    def extract_embedding(model: nn.Module, batch: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract penultimate embedding from torchvision MobileNetV3-Small if available."""
        try:
            if hasattr(model, "features") and hasattr(model, "avgpool") and hasattr(model, "classifier"):
                x = model.features(batch)
                x = model.avgpool(x)
                x = torch.flatten(x, 1)
                if isinstance(model.classifier, nn.Sequential) and len(model.classifier) >= 2:
                    x = model.classifier[:-1](x)
                return x.detach().float()
        except Exception:
            return None
        return None

    def score(
        self,
        logits: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ) -> OODDecision:
        """Score a single sample's logits (+ optional embedding) without crashing."""
        try:
            vec = logits.detach().float().view(-1)
            if vec.numel() == 0 or not bool(torch.isfinite(vec).all()):
                return OODDecision(
                    is_ood=True,
                    reason="non_finite_logits",
                    mode="error_fallback",
                    confidence=0.0,
                    energy=float("inf"),
                    max_cosine_similarity=None,
                    message=ABSTENTION_MESSAGE,
                    warnings=["Model produced non-finite logits; abstained safely."],
                )

            probs = torch.softmax(vec, dim=0)
            conf = float(probs.max().item())
            energy = compute_energy_score(vec, temperature=self.config.temperature)

            max_cos: Optional[float] = None
            reasons: List[str] = []
            warnings: List[str] = []
            mode = "energy_confidence_fallback"

            if self.has_centroids and features is not None:
                fvec = features.detach().float().view(-1)
                if fvec.numel() > 0 and bool(torch.isfinite(fvec).all()):
                    fnorm = F.normalize(fvec, dim=0)
                    sims = []
                    for cvec in self._centroids.values():
                        if cvec.shape == fnorm.shape:
                            sims.append(float(torch.dot(fnorm, cvec.to(fnorm.device)).item()))
                    if sims:
                        max_cos = max(sims)
                        mode = "centroid_energy_confidence"
                        if max_cos < self.config.min_cosine_similarity:
                            reasons.append(
                                f"low_cosine_similarity ({max_cos:.3f} < {self.config.min_cosine_similarity:.2f})"
                            )

            if not math.isfinite(energy) or energy > self.config.max_energy:
                reasons.append(
                    f"high_energy ({energy:.3f} > {self.config.max_energy:.2f})"
                )
            if conf < self.config.min_confidence:
                reasons.append(
                    f"low_confidence ({conf:.3f} < {self.config.min_confidence:.2f})"
                )

            if mode == "energy_confidence_fallback":
                warnings.append(
                    "OOD detector running in energy_confidence_fallback mode (centroids not yet fitted)."
                )

            is_ood = len(reasons) > 0
            return OODDecision(
                is_ood=is_ood,
                reason="; ".join(reasons) if reasons else "in_distribution",
                mode=mode,
                confidence=conf,
                energy=energy,
                max_cosine_similarity=max_cos,
                message=ABSTENTION_MESSAGE if is_ood else "",
                warnings=warnings,
            )
        except Exception as exc:
            return OODDecision(
                is_ood=True,
                reason=f"ood_scoring_error: {exc}",
                mode="error_fallback",
                confidence=0.0,
                energy=float("inf"),
                max_cosine_similarity=None,
                message=ABSTENTION_MESSAGE,
                warnings=[f"OOD scoring encountered an error; abstained safely: {exc}"],
            )
