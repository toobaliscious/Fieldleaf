"""PHASE 8 security validation, path guard, sensor auth hook, and CSV hygiene tests."""

import csv
import hashlib
import hmac
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from src import config
from src.app import dashboard
from src.security.validation import (
    DEFAULT_HMAC_ENV_VAR,
    is_device_allowed,
    resolve_safe_path,
    sanitize_csv_cell,
    validate_and_load_uploaded_image,
    verify_sensor_hmac_signature,
)
from src.storage.session_store import SQLiteSessionStore


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _make_image_bytes(fmt: str = "PNG", size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(40, 120, 60)).save(buf, format=fmt)
    return buf.getvalue()


class TestPhase8Security(unittest.TestCase):
    def test_valid_png_and_jpeg_uploads(self) -> None:
        png_res = validate_and_load_uploaded_image(_FakeUpload("leaf.png", _make_image_bytes("PNG")))
        self.assertTrue(png_res.ok)
        self.assertIsNotNone(png_res.image)
        assert png_res.image is not None
        self.assertEqual(png_res.image.mode, "RGB")

        jpg_res = validate_and_load_uploaded_image(_FakeUpload("leaf.JPG", _make_image_bytes("JPEG")))
        self.assertTrue(jpg_res.ok)
        self.assertIsNotNone(jpg_res.image)

    def test_rejects_bad_extension_empty_oversized_corrupt_and_bomb(self) -> None:
        bad_ext = validate_and_load_uploaded_image(_FakeUpload("script.exe", b"abc"))
        self.assertFalse(bad_ext.ok)
        self.assertIn("extension", (bad_ext.error or "").lower())

        empty = validate_and_load_uploaded_image(_FakeUpload("empty.png", b""))
        self.assertFalse(empty.ok)
        self.assertIn("empty", (empty.error or "").lower())

        oversized = validate_and_load_uploaded_image(
            _FakeUpload("big.png", _make_image_bytes("PNG")),
            max_bytes=10,
        )
        self.assertFalse(oversized.ok)
        self.assertIn("size", (oversized.error or "").lower())

        corrupt = validate_and_load_uploaded_image(_FakeUpload("bad.jpg", b"not-an-image"))
        self.assertFalse(corrupt.ok)

        # Trigger decompression-bomb / pixel-limit guard with tight max_pixels
        bomb = validate_and_load_uploaded_image(
            _FakeUpload("wide.png", _make_image_bytes("PNG", size=(20, 20))),
            max_pixels=100,
        )
        self.assertFalse(bomb.ok)
        self.assertIn("pixel", (bomb.error or "").lower())

    def test_resolve_safe_path_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "allowed"
            root.mkdir()
            valid = root / "model.pt"
            resolved = resolve_safe_path(valid, [root])
            self.assertEqual(resolved, valid.resolve(strict=False))

            escaped = root / ".." / "outside.pt"
            with self.assertRaises(ValueError):
                resolve_safe_path(escaped, [root])

            with self.assertRaises(ValueError):
                resolve_safe_path(str(root / "bad\x00name.pt"), [root])

    def test_device_allowlist_and_hmac_auth_hook(self) -> None:
        self.assertTrue(is_device_allowed("fieldleaf_esp32_01"))
        self.assertTrue(is_device_allowed("fieldleaf_sim_01"))
        self.assertFalse(is_device_allowed("rogue_node"))
        self.assertFalse(is_device_allowed(""))

        payload = b'{"device_id":"fieldleaf_esp32_01","light_lux":300}'
        with patch.dict(os.environ, {}, clear=True):
            disabled = verify_sensor_hmac_signature(payload, None)
            self.assertEqual(disabled.status, "disabled_no_secret_configured")
            self.assertFalse(disabled.required)

        secret = "unit-test-ephemeral-value"
        good_sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
        with patch.dict(os.environ, {DEFAULT_HMAC_ENV_VAR: secret}, clear=True):
            missing = verify_sensor_hmac_signature(payload, None)
            self.assertEqual(missing.status, "missing_signature")
            self.assertTrue(missing.required)

            bad = verify_sensor_hmac_signature(payload, "00" * 32)
            self.assertEqual(bad.status, "invalid_signature")
            self.assertFalse(bad.verified)

            ok = verify_sensor_hmac_signature(payload, good_sig)
            self.assertEqual(ok.status, "verified")
            self.assertTrue(ok.verified)

    def test_csv_formula_injection_sanitization_and_sqlite_export(self) -> None:
        self.assertEqual(sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(sanitize_csv_cell("+1+1"), "'+1+1")
        self.assertEqual(sanitize_csv_cell("-2+2"), "'-2+2")
        self.assertEqual(sanitize_csv_cell("@SUM(A1:A2)"), "'@SUM(A1:A2)")
        self.assertEqual(sanitize_csv_cell("\t=1"), "'\t=1")
        self.assertEqual(sanitize_csv_cell("\r=1"), "'\r=1")
        self.assertEqual(sanitize_csv_cell(42.5), 42.5)
        self.assertIsNone(sanitize_csv_cell(None))

        csv_text = dashboard.format_history_csv(
            [
                {
                    "sample_id": "=EVIL()",
                    "predicted_class": "Spinach",
                    "confidence": 0.9,
                }
            ]
        )
        self.assertIn("'=EVIL()", csv_text)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "sec.sqlite3"
            csv_path = Path(tmp) / "sec.csv"
            store = SQLiteSessionStore(db_path=db_path)
            store.save_record(
                {
                    "sample_id": "+ATTACK",
                    "notes": "@HYPERLINK('x')",
                    "sensor_source_label": "simulated",
                    "predicted_class": config.CLASSES[0],
                    "confidence": 0.88,
                }
            )
            store.export_csv(csv_path)
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sample_id"], "'+ATTACK")
            self.assertEqual(rows[0]["notes"], "'@HYPERLINK('x')")


if __name__ == "__main__":
    unittest.main()
