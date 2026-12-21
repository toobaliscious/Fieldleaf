"""PHASE 11 local auth store, role gating, dataset previews, and FYP overview tests."""

from pathlib import Path
import sqlite3
import tempfile
import unittest

from src import config
from src.app import dashboard
from src.auth.auth_store import (
    DEFAULT_AUTH_DB_PATH,
    SQLiteAuthStore,
    has_permission,
)


class TestPhase11AuthAndUI(unittest.TestCase):
    def test_register_hash_uniqueness_and_no_plaintext_password(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users.sqlite3"
            store = SQLiteAuthStore(db_path=db)

            # Input validation
            self.assertFalse(store.register_user("ab", "strongpass1").ok)
            self.assertFalse(store.register_user("alice", "short").ok)
            self.assertFalse(store.register_user("alice", "strongpass1", role="admin").ok)

            r1 = store.register_user("alice", "strongpass1", role="researcher", display_name="Alice")
            r2 = store.register_user("bob_v", "strongpass1", role="viewer", display_name="Bob")
            self.assertTrue(r1.ok)
            self.assertTrue(r2.ok)
            self.assertFalse(store.register_user("alice", "otherpass2").ok)

            # Verify no plaintext and unique per-user random salts in SQLite
            conn = sqlite3.connect(str(db))
            try:
                rows = conn.execute(
                    "SELECT username, password_hash, password_salt FROM users ORDER BY username"
                ).fetchall()
            finally:
                conn.close()
            self.assertEqual(len(rows), 2)
            for _u, pw_hash, pw_salt in rows:
                self.assertNotIn("strongpass1", pw_hash)
                self.assertNotIn("strongpass1", pw_salt)
            self.assertNotEqual(rows[0][1], rows[1][1])
            self.assertNotEqual(rows[0][2], rows[1][2])

    def test_authenticate_lockout_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users_lock.sqlite3"
            store = SQLiteAuthStore(db_path=db, max_failed_attempts=3, lockout_seconds=120)
            self.assertTrue(store.register_user("carol", "securepass99", role="researcher").ok)

            t0 = 1000.0
            self.assertFalse(store.authenticate("carol", "wrong1", now_ts=t0).ok)
            self.assertFalse(store.authenticate("carol", "wrong2", now_ts=t0 + 1).ok)
            locked = store.authenticate("carol", "wrong3", now_ts=t0 + 2)
            self.assertFalse(locked.ok)
            self.assertGreater(locked.locked_remaining_sec, 0)

            # Even correct password is blocked while locked
            blocked = store.authenticate("carol", "securepass99", now_ts=t0 + 10)
            self.assertFalse(blocked.ok)
            self.assertGreater(blocked.locked_remaining_sec, 0)

            # Unlocks after lockout window expires
            unlocked = store.authenticate("carol", "securepass99", now_ts=t0 + 130)
            self.assertTrue(unlocked.ok)
            assert unlocked.user is not None
            self.assertEqual(unlocked.user.username, "carol")
            self.assertEqual(unlocked.user.role, "researcher")

    def test_role_permissions(self) -> None:
        self.assertTrue(has_permission("viewer", "predict"))
        self.assertTrue(has_permission("viewer", "compare"))
        self.assertFalse(has_permission("viewer", "save_log"))
        self.assertFalse(has_permission("viewer", "edit_ground_truth"))
        self.assertFalse(has_permission("viewer", "export_csv"))

        self.assertTrue(has_permission("researcher", "save_log"))
        self.assertTrue(has_permission("researcher", "edit_ground_truth"))
        self.assertTrue(has_permission("researcher", "export_csv"))
        self.assertFalse(has_permission("researcher", "manage_users"))

        self.assertTrue(has_permission("admin", "manage_users"))
        self.assertFalse(has_permission(None, "view"))

    def test_default_auth_db_path(self) -> None:
        self.assertEqual(DEFAULT_AUTH_DB_PATH.parent.name, "session_logs")
        self.assertEqual(DEFAULT_AUTH_DB_PATH.name, "fieldleaf_users.sqlite3")

    def test_fyp_overview_facts_and_dataset_thumbnails(self) -> None:
        facts = dashboard.get_fyp_overview_facts()
        self.assertIn("Spinacia oleracea", facts["species_note"])
        self.assertIn("Basella alba", facts["species_note"])
        self.assertIn("val_macro_f1=1.0000", facts["baseline_caveat"])
        self.assertIn("multi_seed_summary.json", facts["multi_seed_status"])
        self.assertIn("does NOT run MobileNetV3-Small", facts["hardware_note"])

        thumbs = dashboard.get_dataset_sample_thumbnails(max_per_class=1)
        self.assertEqual(len(thumbs), config.NUM_CLASSES)
        self.assertEqual([t["class"] for t in thumbs], list(config.CLASSES))
        for item in thumbs:
            self.assertTrue(Path(item["path"]).is_file())

        # Graceful fallback when directory is missing
        missing_thumbs = dashboard.get_dataset_sample_thumbnails(
            raw_dir=config.PROJECT_ROOT / "__nonexistent_raw_dir__"
        )
        self.assertEqual(missing_thumbs, [])


if __name__ == "__main__":
    unittest.main()
