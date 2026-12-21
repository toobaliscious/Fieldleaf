"""PHASE 4 dashboard module import, helper, and Exp B warning smoke tests."""

import unittest

from src import config
from src.app import dashboard
from src.hardware.hal import HardwareState
from src.inference.predictor import PredictionResult
from src.models.checkpoint_loader import inspect_model_artifacts


class TestPhase4Dashboard(unittest.TestCase):
    def test_module_helpers_and_scope_disclaimer(self) -> None:
        self.assertIn("Species classification ONLY", dashboard.SCOPE_DISCLAIMER)
        self.assertIn("ESP32", dashboard.SCOPE_DISCLAIMER)
        self.assertEqual(dashboard.GROUND_TRUTH_OPTIONS[0], "")
        self.assertEqual(dashboard.GROUND_TRUTH_OPTIONS[1:], config.CLASSES)

        devices = dashboard.get_device_options()
        self.assertIn("cpu", devices)
        self.assertEqual(devices[0], "cpu")

        self.assertEqual(
            dashboard.get_hardware_badge_text(HardwareState.DISCONNECTED),
            "Hardware Status: Disconnected",
        )
        self.assertEqual(
            dashboard.get_hardware_badge_text(HardwareState.SIMULATED),
            "Hardware Status: Simulated",
        )
        self.assertEqual(
            dashboard.get_hardware_badge_text(HardwareState.PHYSICAL),
            "Hardware Status: Physical",
        )

    def test_exp_b_warning_banner_and_no_fabrication(self) -> None:
        meta_a = inspect_model_artifacts(config.EXP_A_NAME)
        self.assertIsNone(dashboard.get_config_warning_banner(meta_a))

        meta_b = inspect_model_artifacts(config.EXP_B_NAME)
        self.assertTrue(meta_b.config_exists)
        self.assertIsNone(dashboard.get_config_warning_banner(meta_b))

        missing_cfg = config.PROJECT_ROOT / "models" / "__nonexistent_config__.json"
        meta_missing = inspect_model_artifacts(config.EXP_B_NAME, config_path=missing_cfg)
        banner = dashboard.get_config_warning_banner(meta_missing)
        self.assertIsNotNone(banner)
        assert banner is not None
        self.assertIn("missing_config_pending_export", banner)
        self.assertIn("NOT fabricated", banner)

    def test_probability_rows_history_row_and_csv(self) -> None:
        probs = {cls_name: 0.2 for cls_name in config.CLASSES}
        probs["Spinach"] = 0.5
        probs["Purslane"] = 0.1
        probs["Radish Leaves"] = 0.1
        probs["Red Amaranth"] = 0.2
        probs["Sweet Pumpkin Leaves"] = 0.1
        result = PredictionResult(
            predicted_class="Spinach",
            confidence=0.5,
            probabilities=probs,
            experiment=config.EXP_B_NAME,
            inference_time_ms=123.456,
            model_version="exp_b_illum_bg_aug:mobilenet_v3_small",
            config_status="missing_config_pending_export",
            low_confidence_warning=True,
        )

        rows = dashboard.get_probability_rows(result)
        self.assertEqual([r["class"] for r in rows], list(config.CLASSES))
        self.assertAlmostEqual(sum(r["probability"] for r in rows), 1.0, places=6)

        # Ground truth defaults to blank and is never auto-populated from prediction
        hist = dashboard.build_history_row(
            result=result,
            sample_id="S-001",
            manual_lux=450.0,
            device="cpu",
            hardware_state=HardwareState.SIMULATED,
            timestamp_utc="2026-12-21T00:00:00+00:00",
        )
        self.assertEqual(hist["researcher_ground_truth"], "")
        self.assertEqual(hist["hardware_state"], "Simulated")
        self.assertEqual(hist["sample_id"], "S-001")
        self.assertEqual(hist["manual_lux"], 450.0)
        self.assertTrue(hist["low_confidence_warning"])

        csv_text = dashboard.format_history_csv([hist])
        lines = [line for line in csv_text.splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertIn("researcher_ground_truth", lines[0])
        self.assertIn("Spinach", lines[1])
        self.assertIn("S-001", lines[1])


if __name__ == "__main__":
    unittest.main()
