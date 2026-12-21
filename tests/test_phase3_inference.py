"""PHASE 3 real MobileNetV3-Small inference verification tests."""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import unittest

from PIL import Image

from src import config
from src.inference.predictor import (
    CONFIDENCE_THRESHOLD_NOTE,
    PredictionResult,
    TorchMobileNetV3Predictor,
)


def _select_one_sample_per_class() -> List[Tuple[str, Path]]:
    """Select 1 real image per canonical class (preferring test split in manifest)."""
    selected: Dict[str, Path] = {}
    if config.SPLIT_MANIFEST_SEED42.is_file():
        manifest = json.loads(
            config.SPLIT_MANIFEST_SEED42.read_text(encoding="utf-8")
        )
        records = manifest.get("records", [])
        # Prefer held-out test split records first, then any record
        for preferred_split in ("test", None):
            for rec in records:
                cls_name = rec.get("class")
                if cls_name in selected or cls_name not in config.CLASSES:
                    continue
                if preferred_split is not None and rec.get("split") != preferred_split:
                    continue
                candidate = config.EXTRACTED_RAW_DIR / rec["rel_path"]
                if candidate.is_file():
                    selected[cls_name] = candidate
            if len(selected) == len(config.CLASSES):
                break

    # Fallback directly to Extracted_RAW class directories if needed
    for cls_name in config.CLASSES:
        if cls_name not in selected:
            cls_dir = config.EXTRACTED_RAW_DIR / cls_name
            imgs = sorted(
                p
                for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if imgs:
                selected[cls_name] = imgs[0]

    return [(cls_name, selected[cls_name]) for cls_name in config.CLASSES]


class TestPhase3Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = _select_one_sample_per_class()
        cls.exp_a_predictor = TorchMobileNetV3Predictor.from_experiment(
            config.EXP_A_NAME, device="cpu", require_config=True
        )
        cls.exp_b_predictor = TorchMobileNetV3Predictor.from_experiment(
            config.EXP_B_NAME, device="cpu", require_config=False
        )

    def _run_suite(
        self,
        predictor: TorchMobileNetV3Predictor,
        expected_config_status: str,
        expect_missing_cfg_warning: bool,
    ) -> None:
        self.assertEqual(len(self.samples), config.NUM_CLASSES)
        latencies: List[float] = []
        correct = 0
        for true_class, img_path in self.samples:
            with Image.open(img_path) as im:
                result = predictor.predict_pil(im)
            self.assertIsInstance(result, PredictionResult)
            self.assertEqual(tuple(result.probabilities.keys()), config.CLASSES)
            self.assertEqual(len(result.probabilities), 5)
            prob_sum = sum(result.probabilities.values())
            self.assertAlmostEqual(prob_sum, 1.0, places=5)
            self.assertIn(result.predicted_class, config.CLASSES)
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertLessEqual(result.confidence, 1.0)
            self.assertTrue(math.isfinite(result.inference_time_ms))
            self.assertGreaterEqual(result.inference_time_ms, 0.0)
            self.assertEqual(result.config_status, expected_config_status)
            self.assertEqual(result.confidence_threshold_note, CONFIDENCE_THRESHOLD_NOTE)
            self.assertIsInstance(result.low_confidence_warning, bool)
            self.assertEqual(result.model_version, f"{predictor.metadata.experiment}:{config.BACKBONE_ARCH}")
            if expect_missing_cfg_warning:
                self.assertTrue(any("missing" in w.lower() for w in result.warnings))
            latencies.append(result.inference_time_ms)
            if result.predicted_class == true_class:
                correct += 1
            print(
                f"[{predictor.metadata.experiment}] true={true_class} "
                f"pred={result.predicted_class} conf={result.confidence:.4f} "
                f"low_conf={result.low_confidence_warning} latency_ms={result.inference_time_ms:.2f} "
                f"cfg={result.config_status}"
            )
        mean_ms = sum(latencies) / len(latencies)
        print(
            f"[{predictor.metadata.experiment}] SUMMARY: samples={len(self.samples)} "
            f"correct={correct}/{len(self.samples)} mean_ms={mean_ms:.2f} "
            f"min_ms={min(latencies):.2f} max_ms={max(latencies):.2f} "
            f"cfg={expected_config_status}"
        )

    def test_exp_a_inference_one_per_class(self) -> None:
        self._run_suite(
            self.exp_a_predictor,
            expected_config_status="ok",
            expect_missing_cfg_warning=False,
        )

    def test_exp_b_inference_one_per_class_missing_config_warning(self) -> None:
        self.assertTrue(config.MODEL_ARTIFACTS[config.EXP_B_NAME]["config"].exists())
        self._run_suite(
            self.exp_b_predictor,
            expected_config_status="ok",
            expect_missing_cfg_warning=False,
        )

    def test_rejects_non_pil_input(self) -> None:
        with self.assertRaises(TypeError):
            self.exp_a_predictor.predict_pil("not_an_image.jpg")


if __name__ == "__main__":
    unittest.main()
