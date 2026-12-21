"""PHASE 5 side-by-side Exp A vs Exp B comparison verification tests."""

import json
import math
from pathlib import Path
import unittest

from PIL import Image

from src import config
from src.app import dashboard
from src.inference.comparator import (
    ModelComparisonResult,
    compare_models_on_pil,
    compare_predictions,
    format_comparison_delta_rows,
)
from src.inference.predictor import PredictionResult, TorchMobileNetV3Predictor


def _get_one_test_image() -> Path:
    if config.SPLIT_MANIFEST_SEED42.is_file():
        manifest = json.loads(
            config.SPLIT_MANIFEST_SEED42.read_text(encoding="utf-8")
        )
        for rec in manifest.get("records", []):
            if rec.get("split") == "test" and rec.get("class") == "Spinach":
                p = config.EXTRACTED_RAW_DIR / rec["rel_path"]
                if p.is_file():
                    return p
    imgs = sorted((config.EXTRACTED_RAW_DIR / "Spinach").iterdir())
    return imgs[0]


class TestPhase5Comparison(unittest.TestCase):
    def test_compare_predictions_math_and_warnings(self) -> None:
        probs_a = {c: 0.1 for c in config.CLASSES}
        probs_a["Spinach"] = 0.6
        probs_b = {c: 0.05 for c in config.CLASSES}
        probs_b["Spinach"] = 0.8

        res_a = PredictionResult(
            predicted_class="Spinach",
            confidence=0.6,
            probabilities=probs_a,
            experiment=config.EXP_A_NAME,
            config_status="ok",
        )
        res_b = PredictionResult(
            predicted_class="Spinach",
            confidence=0.8,
            probabilities=probs_b,
            experiment=config.EXP_B_NAME,
            config_status="missing_config_pending_export",
        )
        cmp_res = compare_predictions(res_a, res_b)
        self.assertTrue(cmp_res.top1_agreement)
        self.assertAlmostEqual(cmp_res.confidence_delta_b_minus_a, 0.2, places=6)
        self.assertAlmostEqual(
            cmp_res.probability_deltas_b_minus_a["Spinach"], 0.2, places=6
        )
        self.assertTrue(
            any("missing_config_pending_export" in w for w in cmp_res.warnings)
        )
        rows = format_comparison_delta_rows(cmp_res)
        self.assertEqual([r["class"] for r in rows], list(config.CLASSES))

    def test_real_side_by_side_exp_a_vs_exp_b(self) -> None:
        img_path = _get_one_test_image()
        pred_a = TorchMobileNetV3Predictor.from_experiment(
            config.EXP_A_NAME, device="cpu", require_config=True
        )
        pred_b = TorchMobileNetV3Predictor.from_experiment(
            config.EXP_B_NAME, device="cpu", require_config=False
        )
        with Image.open(img_path) as im:
            cmp_res = compare_models_on_pil(
                im, exp_a_predictor=pred_a, exp_b_predictor=pred_b, device="cpu"
            )
        self.assertIsInstance(cmp_res, ModelComparisonResult)
        self.assertEqual(cmp_res.exp_a_config_status, "ok")
        self.assertEqual(cmp_res.exp_b_config_status, "ok")
        self.assertTrue(config.MODEL_ARTIFACTS[config.EXP_B_NAME]["config"].exists())
        self.assertEqual(tuple(cmp_res.probability_deltas_b_minus_a.keys()), config.CLASSES)
        self.assertTrue(math.isfinite(cmp_res.confidence_delta_b_minus_a))
        print(
            f"[COMPARE] image={img_path.name} "
            f"agree={cmp_res.top1_agreement} "
            f"exp_a={cmp_res.exp_a.predicted_class} ({cmp_res.exp_a.confidence:.4f}, cfg={cmp_res.exp_a_config_status}) "
            f"exp_b={cmp_res.exp_b.predicted_class} ({cmp_res.exp_b.confidence:.4f}, cfg={cmp_res.exp_b_config_status}) "
            f"conf_delta_b_minus_a={cmp_res.confidence_delta_b_minus_a:+.4f} "
            f"prob_deltas_b_minus_a={ {k: round(v, 4) for k, v in cmp_res.probability_deltas_b_minus_a.items()} }"
        )

    def test_seed42_reference_note_and_ceiling_caveat(self) -> None:
        note = dashboard.get_seed42_reference_note()
        self.assertIn("val_macro_f1=1.0000", note)
        self.assertIn("comparison_exp_a_vs_exp_b.json", note)


if __name__ == "__main__":
    unittest.main()
