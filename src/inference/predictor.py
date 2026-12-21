"""Species-only MobileNetV3-Small inference implementation (PHASE 3)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional

from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms

from src.config import (
    BACKBONE_ARCH,
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    SCOPE_LABEL,
)
from src.inference.ood import (
    ABSTENTION_LABEL,
    ABSTENTION_MESSAGE,
    FeatureCentroidOODDetector,
)
from src.models.checkpoint_loader import (
    ModelLoadMetadata,
    load_mobilenetv3_checkpoint,
)

DEFAULT_LOW_CONFIDENCE_THRESHOLD: float = 0.60
CONFIDENCE_THRESHOLD_NOTE: str = (
    "uncalibrated_heuristic_until_val_calibrated"
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured species-only prediction output."""

    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    experiment: str
    inference_time_ms: float = 0.0
    model_version: str = ""
    config_status: str = ""
    low_confidence_warning: bool = False
    confidence_threshold_note: str = CONFIDENCE_THRESHOLD_NOTE
    scope: str = SCOPE_LABEL
    warnings: List[str] = field(default_factory=list)
    is_ood: bool = False
    display_label: str = ""
    abstention_message: str = ""
    ood_mode: str = "energy_confidence_fallback"
    energy_score: Optional[float] = None
    max_cosine_similarity: Optional[float] = None


class LeafPredictor(ABC):
    """Abstract predictor interface for species-only leaf classification."""

    @abstractmethod
    def predict_pil(self, image: object) -> PredictionResult:
        """Run species classification on a PIL Image."""
        raise NotImplementedError("Subclasses must implement LeafPredictor.predict_pil.")


class TorchMobileNetV3Predictor(LeafPredictor):
    """PyTorch MobileNetV3-Small predictor using loader-provided metadata."""

    def __init__(
        self,
        model: nn.Module,
        metadata: ModelLoadMetadata,
        device: str = "cpu",
        low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
        model_version: Optional[str] = None,
        ood_detector: Optional[FeatureCentroidOODDetector] = None,
    ) -> None:
        if not 0.0 <= low_confidence_threshold <= 1.0:
            raise ValueError(
                f"low_confidence_threshold must be in [0, 1], got {low_confidence_threshold}"
            )
        target_device = torch.device(device)
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device explicitly requested, but torch.cuda.is_available() is False."
            )

        self.model = model.to(target_device)
        self.model.eval()
        self.metadata = metadata
        self.device = target_device
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.model_version = (
            model_version
            if model_version is not None
            else f"{metadata.experiment}:{BACKBONE_ARCH}"
        )
        self.ood_detector = (
            ood_detector if ood_detector is not None else FeatureCentroidOODDetector()
        )

        image_size = int(metadata.image_size or IMAGE_SIZE)
        mean = tuple(metadata.mean or IMAGENET_MEAN)
        std = tuple(metadata.std or IMAGENET_STD)
        self._image_size = image_size
        self._tensor_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    @classmethod
    def from_experiment(
        cls,
        experiment: str,
        device: str = "cpu",
        require_config: bool = False,
        low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
        ood_detector: Optional[FeatureCentroidOODDetector] = None,
    ) -> "TorchMobileNetV3Predictor":
        """Load checkpoint via checkpoint_loader and construct predictor."""
        model, metadata = load_mobilenetv3_checkpoint(
            experiment=experiment,
            device=device,
            require_config=require_config,
        )
        return cls(
            model=model,
            metadata=metadata,
            device=device,
            low_confidence_threshold=low_confidence_threshold,
            ood_detector=ood_detector,
        )

    def preprocess_pil(self, image: Image.Image) -> torch.Tensor:
        """Apply EXIF transpose, RGB conversion, 224x224 resize, and ImageNet norm."""
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resized = rgb.resize(
            (self._image_size, self._image_size), Image.Resampling.BILINEAR
        )
        tensor = self._tensor_tf(resized)
        return tensor.unsqueeze(0)

    def predict_pil(self, image: object) -> PredictionResult:
        """Run species classification on a PIL Image with inference_mode timing."""
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected PIL.Image.Image, got {type(image).__name__}"
            )

        t0 = time.perf_counter()
        batch = self.preprocess_pil(image).to(self.device)
        with torch.inference_mode():
            logits = self.model(batch)
            embedding = self.ood_detector.extract_embedding(self.model, batch)
            probs_tensor = torch.softmax(logits, dim=1)[0].detach().cpu()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        meta_classes = tuple(self.metadata.classes)
        raw_probs: Dict[str, float] = {
            cls_name: float(probs_tensor[idx].item())
            for idx, cls_name in enumerate(meta_classes)
        }
        # Present all 5 probabilities in canonical config.CLASSES order
        if set(meta_classes) == set(CLASSES):
            ordered_probs: Dict[str, float] = {
                cls_name: raw_probs[cls_name] for cls_name in CLASSES
            }
        else:
            ordered_probs = raw_probs

        predicted_class = max(ordered_probs, key=ordered_probs.__getitem__)
        confidence = ordered_probs[predicted_class]
        low_conf = confidence < self.low_confidence_threshold

        ood_dec = self.ood_detector.score(logits=logits[0], features=embedding)
        warnings: List[str] = list(self.metadata.warnings)
        warnings.extend(ood_dec.warnings)
        if low_conf:
            warnings.append(
                f"Low confidence ({confidence:.4f} < {self.low_confidence_threshold:.2f}; "
                f"{CONFIDENCE_THRESHOLD_NOTE})."
            )
        if ood_dec.is_ood:
            warnings.append(f"OOD flag ({ood_dec.reason}): {ABSTENTION_MESSAGE}")

        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=ordered_probs,
            experiment=self.metadata.experiment,
            inference_time_ms=elapsed_ms,
            model_version=self.model_version,
            config_status=self.metadata.config_status,
            low_confidence_warning=low_conf,
            confidence_threshold_note=CONFIDENCE_THRESHOLD_NOTE,
            scope=self.metadata.scope,
            warnings=warnings,
            is_ood=ood_dec.is_ood,
            display_label=ABSTENTION_LABEL if ood_dec.is_ood else predicted_class,
            abstention_message=ood_dec.message,
            ood_mode=ood_dec.mode,
            energy_score=ood_dec.energy,
            max_cosine_similarity=ood_dec.max_cosine_similarity,
        )
