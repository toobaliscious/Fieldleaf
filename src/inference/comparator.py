"""Side-by-side Exp A vs Exp B inference comparison helper (PHASE 5)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src import config
from src.inference.predictor import PredictionResult, TorchMobileNetV3Predictor


@dataclass(frozen=True)
class ModelComparisonResult:
    """Structured side-by-side comparison of Exp A and Exp B on one image."""

    exp_a: PredictionResult
    exp_b: PredictionResult
    top1_agreement: bool
    confidence_delta_b_minus_a: float
    probability_deltas_b_minus_a: Dict[str, float]
    exp_a_config_status: str
    exp_b_config_status: str
    warnings: List[str] = field(default_factory=list)


def compare_predictions(
    exp_a_result: PredictionResult,
    exp_b_result: PredictionResult,
) -> ModelComparisonResult:
    """Compute agreement, confidence delta, and per-class probability deltas (B - A)."""
    top1_agreement = exp_a_result.predicted_class == exp_b_result.predicted_class
    confidence_delta = float(exp_b_result.confidence) - float(exp_a_result.confidence)

    prob_deltas: Dict[str, float] = {
        cls_name: float(exp_b_result.probabilities.get(cls_name, 0.0))
        - float(exp_a_result.probabilities.get(cls_name, 0.0))
        for cls_name in config.CLASSES
    }

    warnings: List[str] = []
    for label, res in (("Exp A", exp_a_result), ("Exp B", exp_b_result)):
        if res.config_status != "ok":
            warnings.append(
                f"{label} ({res.experiment}) config_status='{res.config_status}' "
                "(pending authentic Colab export; NOT fabricated on disk)."
            )
        for w in res.warnings:
            if w not in warnings:
                warnings.append(w)

    return ModelComparisonResult(
        exp_a=exp_a_result,
        exp_b=exp_b_result,
        top1_agreement=top1_agreement,
        confidence_delta_b_minus_a=confidence_delta,
        probability_deltas_b_minus_a=prob_deltas,
        exp_a_config_status=exp_a_result.config_status,
        exp_b_config_status=exp_b_result.config_status,
        warnings=warnings,
    )


def compare_models_on_pil(
    image: object,
    exp_a_predictor: Optional[TorchMobileNetV3Predictor] = None,
    exp_b_predictor: Optional[TorchMobileNetV3Predictor] = None,
    device: str = "cpu",
) -> ModelComparisonResult:
    """Run both Exp A and Exp B on the same PIL image and return comparison metrics.

    Does NOT fabricate `models/exp_b_illum_bg_aug/model_config.json`; loads Exp B with
    `require_config=False` and surfaces the missing-config warning explicitly.
    """
    pred_a = (
        exp_a_predictor
        if exp_a_predictor is not None
        else TorchMobileNetV3Predictor.from_experiment(
            config.EXP_A_NAME, device=device, require_config=True
        )
    )
    pred_b = (
        exp_b_predictor
        if exp_b_predictor is not None
        else TorchMobileNetV3Predictor.from_experiment(
            config.EXP_B_NAME, device=device, require_config=False
        )
    )

    res_a = pred_a.predict_pil(image)
    res_b = pred_b.predict_pil(image)
    return compare_predictions(res_a, res_b)


def format_comparison_delta_rows(
    comparison: ModelComparisonResult,
) -> List[Dict[str, object]]:
    """Format canonical 5-class probability comparison rows for table/chart display."""
    rows: List[Dict[str, object]] = []
    for cls_name in config.CLASSES:
        p_a = float(comparison.exp_a.probabilities.get(cls_name, 0.0))
        p_b = float(comparison.exp_b.probabilities.get(cls_name, 0.0))
        delta = float(comparison.probability_deltas_b_minus_a.get(cls_name, p_b - p_a))
        rows.append(
            {
                "class": cls_name,
                "exp_a_pct": round(p_a * 100.0, 2),
                "exp_b_pct": round(p_b * 100.0, 2),
                "delta_b_minus_a_pct": round(delta * 100.0, 2),
            }
        )
    return rows
