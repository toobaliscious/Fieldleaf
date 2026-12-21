"""PHASE 2 structural, config, checkpoint-loader, and HAL verification tests."""

import json
import unittest

from src import config
from src.hardware.hal import HardwareAdapter, HardwareState, validate_ndjson_line
from src.inference.predictor import LeafPredictor, PredictionResult
from src.models.checkpoint_loader import inspect_model_artifacts, load_mobilenetv3_checkpoint
from src.storage.session_store import SessionStore


class TestPhase2Structure(unittest.TestCase):
    def test_config_constants_and_scope(self) -> None:
        self.assertEqual(
            config.CLASSES,
            (
                "Purslane",
                "Radish Leaves",
                "Red Amaranth",
                "Spinach",
                "Sweet Pumpkin Leaves",
            ),
        )
        self.assertEqual(config.NUM_CLASSES, 5)
        self.assertEqual(config.IMAGE_SIZE, 224)
        self.assertEqual(config.IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(config.IMAGENET_STD, (0.229, 0.224, 0.225))
        self.assertTrue(config.SPECIES_CLASSIFICATION_ONLY)
        self.assertFalse(config.DISEASE_DETECTION_SUPPORTED)
        self.assertFalse(config.EDIBILITY_CLAIMS_SUPPORTED)

    def test_preserved_dataset_paths_exist(self) -> None:
        self.assertTrue(config.DATASET_DIR.is_dir())
        self.assertTrue(config.EXTRACTED_RAW_DIR.is_dir())
        self.assertTrue(config.SPLIT_MANIFEST_SEED42.is_file())
        self.assertTrue(config.LOCAL_RUNS_DIR.is_dir())

    def test_exp_a_metadata_and_checkpoint_load(self) -> None:
        meta = inspect_model_artifacts(config.EXP_A_NAME)
        self.assertTrue(meta.checkpoint_exists)
        self.assertTrue(meta.config_exists)
        self.assertEqual(meta.config_source, "colab_export")
        self.assertEqual(meta.config_status, "ok")
        self.assertEqual(meta.classes, config.CLASSES)

        model, loaded_meta = load_mobilenetv3_checkpoint(
            config.EXP_A_NAME, device="cpu", require_config=True
        )
        self.assertEqual(loaded_meta.config_status, "ok")
        self.assertFalse(model.training)

    def test_exp_b_missing_config_reported_not_fabricated(self) -> None:
        # Check actual authentic Exp B config now present on disk
        meta = inspect_model_artifacts(config.EXP_B_NAME)
        self.assertTrue(meta.checkpoint_exists)
        self.assertTrue(meta.config_exists)
        self.assertEqual(meta.config_status, "ok")
        self.assertEqual(meta.classes, config.CLASSES)

        # Also verify defensive missing-config fallback behavior with a nonexistent path
        missing_cfg = config.PROJECT_ROOT / "models" / "__nonexistent_config__.json"
        fallback_meta = inspect_model_artifacts(config.EXP_B_NAME, config_path=missing_cfg)
        self.assertFalse(fallback_meta.config_exists)
        self.assertEqual(fallback_meta.config_source, "pending_fallback_defaults")
        self.assertEqual(fallback_meta.config_status, "missing_config_pending_export")
        self.assertTrue(any("NOT fabricated" in w for w in fallback_meta.warnings))
        with self.assertRaises(FileNotFoundError):
            load_mobilenetv3_checkpoint(
                config.EXP_B_NAME, device="cpu", config_path=missing_cfg, require_config=True
            )

    def test_exp_b_checkpoint_loads_with_in_memory_fallback(self) -> None:
        model, loaded_meta = load_mobilenetv3_checkpoint(
            config.EXP_B_NAME, device="cpu", require_config=True
        )
        self.assertEqual(loaded_meta.config_status, "ok")
        self.assertTrue(loaded_meta.config_exists)
        self.assertFalse(model.training)

    def test_hal_states_and_ndjson_validation(self) -> None:
        adapter = HardwareAdapter()
        self.assertEqual(adapter.state, HardwareState.DISCONNECTED)
        adapter.set_state(HardwareState.SIMULATED)
        self.assertEqual(adapter.state, HardwareState.SIMULATED)
        adapter.set_state(HardwareState.PHYSICAL)
        self.assertEqual(adapter.state, HardwareState.PHYSICAL)

        valid_line = json.dumps(
            {
                "timestamp": "2026-12-21T00:00:00Z",
                "source": "sim_node_1",
                "state": "Simulated",
                "temperature_c": 22.5,
                "humidity_pct": 61.0,
            }
        )
        ok = adapter.parse_frame(valid_line)
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.errors, [])

        bad_json = validate_ndjson_line("{not-json")
        self.assertFalse(bad_json.is_valid)

        missing_fields = validate_ndjson_line(json.dumps({"temperature_c": 20.0}))
        self.assertFalse(missing_fields.is_valid)
        self.assertTrue(any("timestamp" in e for e in missing_fields.errors))
        self.assertTrue(any("source" in e for e in missing_fields.errors))

        bad_type = validate_ndjson_line(
            json.dumps(
                {
                    "timestamp": "2026-12-21T00:00:00Z",
                    "source": "sim_node_1",
                    "temperature_c": "warm",
                }
            )
        )
        self.assertFalse(bad_type.is_valid)

    def test_stubs_are_importable_abstract_interfaces(self) -> None:
        with self.assertRaises(TypeError):
            LeafPredictor()  # type: ignore[abstract]
        with self.assertRaises(TypeError):
            SessionStore()  # type: ignore[abstract]
        sample = PredictionResult(
            predicted_class="Spinach",
            confidence=0.95,
            probabilities={"Spinach": 0.95},
            experiment=config.EXP_A_NAME,
        )
        self.assertEqual(sample.scope, config.SCOPE_LABEL)


if __name__ == "__main__":
    unittest.main()
