"""PHASE 10 documentation, .gitignore, and read-only calibration panel tests."""

import unittest

from src import config
from src.app import dashboard


class TestPhase10DocsAndCalibration(unittest.TestCase):
    def test_readme_and_viva_checklist_exist_with_honest_caveats(self) -> None:
        readme = config.PROJECT_ROOT / "README.md"
        checklist = config.PROJECT_ROOT / "docs" / "demo_and_viva_checklist.md"
        gitignore = config.PROJECT_ROOT / ".gitignore"

        self.assertTrue(readme.is_file())
        self.assertTrue(checklist.is_file())
        self.assertTrue(gitignore.is_file())

        r_text = readme.read_text(encoding="utf-8")
        self.assertIn("val_macro_f1=1.0000", r_text)
        self.assertIn("multi_seed_summary.json", r_text)
        self.assertIn("does NOT run MobileNetV3-Small", r_text)
        self.assertIn("streamlit run", r_text)
        self.assertIn("Purslane", r_text)
        self.assertIn("Sweet Pumpkin Leaves", r_text)

        c_text = checklist.read_text(encoding="utf-8")
        self.assertIn("Identify Leaf", c_text)
        self.assertIn("Compare Exp A vs B", c_text)
        self.assertIn("Session Log & CSV", c_text)
        self.assertIn("Sensors & Guide", c_text)
        self.assertIn("never auto-populated", c_text)

        g_text = gitignore.read_text(encoding="utf-8")
        self.assertIn(".venv/", g_text)
        self.assertIn("__pycache__/", g_text)
        self.assertIn("*.sqlite3", g_text)

    def test_calibration_summary_loader_is_read_only_and_authentic(self) -> None:
        cal_path = dashboard.find_calibration_json()
        self.assertIsNotNone(cal_path)
        assert cal_path is not None
        self.assertEqual(cal_path.name, "calibration_and_bootstrap_seed42.json")

        data = dashboard.load_calibration_summary()
        self.assertIsInstance(data, dict)
        assert data is not None
        self.assertIn(config.EXP_A_NAME, data)
        self.assertIn(config.EXP_B_NAME, data)
        self.assertAlmostEqual(data[config.EXP_A_NAME]["val_temperature_T"], 0.3436, places=4)
        self.assertAlmostEqual(data[config.EXP_B_NAME]["val_temperature_T"], 0.4668, places=4)
        self.assertEqual(len(data[config.EXP_A_NAME]["test_errors"]), 3)
        self.assertEqual(len(data[config.EXP_B_NAME]["test_errors"]), 3)


if __name__ == "__main__":
    unittest.main()
