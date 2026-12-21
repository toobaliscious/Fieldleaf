"""PHASE 12 OOD detector, abstention, and external evaluation harness tests."""

import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from scripts import eval_external
from src import config
from src.inference.ood import (
    ABSTENTION_LABEL,
    ABSTENTION_MESSAGE,
    FeatureCentroidOODDetector,
    OODConfig,
    build_ood_tensor,
    compute_energy_score,
)
from src.inference.predictor import TorchMobileNetV3Predictor


class TestPhase12OOD(unittest.TestCase):
    def test_abstention_message_exact(self) -> None:
        self.assertEqual(
            ABSTENTION_MESSAGE,
            "Unable to identify reliably — this image may be outside FieldLeaf's supported classes.",
        )
        self.assertEqual(ABSTENTION_LABEL, "Unpredicted / Outside Supported Classes")

    def test_build_ood_tensor_handles_rgb_rgba_grayscale_and_tensor(self) -> None:
        for mode in ("RGB", "RGBA", "L"):
            im = Image.new(mode, (64, 48), color=120)
            t = build_ood_tensor(im)
            self.assertEqual(tuple(t.shape), (1, 3, 224, 224))
            self.assertTrue(bool(torch.isfinite(t).all()))

        raw_t = torch.zeros(3, 224, 224)
        out_t = build_ood_tensor(raw_t)
        self.assertEqual(tuple(out_t.shape), (1, 3, 224, 224))

    def test_fallback_mode_and_non_finite_safety(self) -> None:
        det = FeatureCentroidOODDetector(OODConfig(min_confidence=0.60, max_energy=-1.5))
        self.assertFalse(det.has_centroids)

        low_conf_logits = torch.tensor([0.2, 0.1, 0.1, 0.1, 0.1])
        dec = det.score(low_conf_logits)
        self.assertTrue(dec.is_ood)
        self.assertEqual(dec.mode, "energy_confidence_fallback")
        self.assertEqual(dec.message, ABSTENTION_MESSAGE)

        nan_logits = torch.tensor([float("nan"), 1.0, 0.0, 0.0, 0.0])
        dec_nan = det.score(nan_logits)
        self.assertTrue(dec_nan.is_ood)
        self.assertEqual(dec_nan.mode, "error_fallback")
        self.assertEqual(dec_nan.message, ABSTENTION_MESSAGE)

    def test_fit_save_load_centroids_roundtrip(self) -> None:
        feats = torch.eye(5)
        labels = [0, 1, 2, 3, 4]
        det = FeatureCentroidOODDetector(
            OODConfig(min_confidence=0.50, max_energy=-1.0, min_cosine_similarity=0.60)
        )
        det.fit_from_features(feats, labels, classes=config.CLASSES)
        self.assertTrue(det.has_centroids)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ood_centroids.json"
            det.save(p)
            loaded = FeatureCentroidOODDetector.load(p)
            self.assertTrue(loaded.has_centroids)

            strong_logits = torch.tensor([6.0, 0.0, 0.0, 0.0, 0.0])
            in_dec = loaded.score(strong_logits, features=torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
            self.assertFalse(in_dec.is_ood)
            self.assertEqual(in_dec.mode, "centroid_energy_confidence")
            self.assertIsNotNone(in_dec.max_cosine_similarity)
            self.assertGreater(in_dec.max_cosine_similarity or 0.0, 0.99)

            # Negative/orthogonal embedding -> rejected as OOD
            ood_dec = loaded.score(strong_logits, features=torch.tensor([-1.0, 0.0, 0.0, 0.0, 0.0]))
            self.assertTrue(ood_dec.is_ood)
            self.assertIn("low_cosine_similarity", ood_dec.reason)
            self.assertEqual(ood_dec.message, ABSTENTION_MESSAGE)

    def test_predictor_surfaces_ood_fields_non_fatally(self) -> None:
        pred = TorchMobileNetV3Predictor.from_experiment(
            config.EXP_A_NAME, device="cpu", require_config=True
        )
        blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
        res = pred.predict_pil(blank)
        self.assertIsInstance(res.is_ood, bool)
        self.assertTrue(bool(res.display_label))
        self.assertEqual(res.ood_mode, "energy_confidence_fallback")
        self.assertIsNotNone(res.energy_score)
        self.assertTrue(math.isfinite(compute_energy_score(torch.tensor([2.0, 0.0, 0.0]))))

    def test_eval_external_handles_missing_manifest_cleanly(self) -> None:
        report = eval_external.evaluate_manifest(
            manifest_path=config.PROJECT_ROOT / "Dataset" / "__nonexistent_ext__" / "manifest.json"
        )
        self.assertEqual(report["status"], "pending_external_manifest")


if __name__ == "__main__":
    unittest.main()
