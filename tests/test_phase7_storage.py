"""PHASE 7 SQLiteSessionStore and CSV export verification tests."""

import csv
from pathlib import Path
import tempfile
import unittest

from src import config
from src.storage.session_store import (
    DEFAULT_CSV_PATH,
    DEFAULT_SQLITE_PATH,
    SESSION_COLUMNS,
    SQLiteSessionStore,
    validate_ground_truth_label,
)


class TestPhase7Storage(unittest.TestCase):
    def test_sqlite_save_list_update_and_export_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "nested" / "fieldleaf_test.sqlite3"
            csv_path = Path(tmp) / "exports" / "fieldleaf_test.csv"
            store = SQLiteSessionStore(db_path=db_path)
            self.assertTrue(db_path.is_file())

            # Ground truth omitted -> stored as NULL/None, never auto-populated
            rec_id = store.save_record(
                {
                    "sample_id": "S-101",
                    "sensor_source_label": "simulated",
                    "device_id": "fieldleaf_sim_01",
                    "temperature_c": 24.5,
                    "humidity_percent": 58.0,
                    "light_lux": 420.0,
                    "model_version": "exp_b_illum_bg_aug:mobilenet_v3_small",
                    "config_status": "ok",
                    "predicted_class": "Spinach",
                    "confidence": 0.9223,
                    "inference_time_ms": 310.5,
                    "low_confidence_warning": False,
                    "notes": "smoke test",
                }
            )
            records = store.list_records(limit=10)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["record_id"], rec_id)
            self.assertEqual(rec["sensor_source_label"], "simulated")
            self.assertEqual(rec["device_id"], "fieldleaf_sim_01")
            self.assertEqual(rec["predicted_class"], "Spinach")
            self.assertIsNone(rec["confirmed_ground_truth"])

            # Update ground truth manually
            updated = store.update_ground_truth(
                rec_id, confirmed_ground_truth="Spinach", notes="verified by researcher"
            )
            self.assertTrue(updated)
            records_after = store.list_records(limit=10)
            self.assertEqual(records_after[0]["confirmed_ground_truth"], "Spinach")
            self.assertEqual(records_after[0]["notes"], "verified by researcher")

            # Export CSV via csv.DictWriter
            exported = store.export_csv(csv_path)
            self.assertTrue(exported.is_file())
            with exported.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), SESSION_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["record_id"], rec_id)
            self.assertEqual(rows[0]["confirmed_ground_truth"], "Spinach")

    def test_validation_rejects_bad_source_and_bad_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteSessionStore(db_path=Path(tmp) / "test.sqlite3")
            with self.assertRaises(ValueError):
                store.save_record(
                    {
                        "sensor_source_label": "bogus_source",
                        "predicted_class": "Spinach",
                    }
                )
            with self.assertRaises(ValueError):
                store.save_record(
                    {
                        "sensor_source_label": "disconnected",
                        "predicted_class": "Spinach",
                        "confirmed_ground_truth": "Tomato",
                    }
                )
            self.assertIsNone(validate_ground_truth_label(""))
            self.assertIsNone(validate_ground_truth_label(None))
            self.assertEqual(validate_ground_truth_label(config.CLASSES[0]), config.CLASSES[0])

    def test_default_paths_under_outputs_session_logs(self) -> None:
        self.assertEqual(DEFAULT_SQLITE_PATH.parent.name, "session_logs")
        self.assertEqual(DEFAULT_SQLITE_PATH.name, "fieldleaf_sessions.sqlite3")
        self.assertEqual(DEFAULT_CSV_PATH.parent.name, "session_logs")
        self.assertEqual(DEFAULT_CSV_PATH.name, "fieldleaf_session_log.csv")


if __name__ == "__main__":
    unittest.main()
