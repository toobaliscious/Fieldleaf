"""PHASE 9 hardware prep artifacts and serial_bridge verification tests."""

import hashlib
import hmac
import json
import os
import unittest
from unittest.mock import patch

from src import config
from src.hardware.hal import HardwareState
from src.hardware.serial_bridge import (
    DEFAULT_MAX_LINE_BYTES,
    SerialTelemetryBridge,
    parse_serial_ndjson_line,
)
from src.security.validation import DEFAULT_HMAC_ENV_VAR


class TestPhase9HardwarePrep(unittest.TestCase):
    def test_firmware_and_wiring_artifacts_exist_and_document_limits(self) -> None:
        ino_path = config.PROJECT_ROOT / "hardware" / "firmware" / "esp32_env_telemetry.ino"
        doc_path = config.PROJECT_ROOT / "hardware" / "wiring" / "pinout_and_safety.md"
        self.assertTrue(ino_path.is_file())
        self.assertTrue(doc_path.is_file())

        ino_text = ino_path.read_text(encoding="utf-8")
        self.assertIn("BH1750", ino_text)
        self.assertIn("DHT", ino_text)
        self.assertIn("fieldleaf_esp32_01", ino_text)
        self.assertIn("UNBUILT", ino_text)
        self.assertIn("does NOT run MobileNetV3-Small", ino_text)

        doc_text = doc_path.read_text(encoding="utf-8")
        self.assertIn("3.3 V", doc_text)
        self.assertIn("Common ground", doc_text)
        self.assertIn("MOSFET", doc_text)
        self.assertIn("sensor's position", doc_text)
        self.assertIn("Species classification only", doc_text)

    def test_serial_bridge_validates_and_rejects_untrusted_ndjson(self) -> None:
        valid_frame = json.dumps(
            {
                "device_id": "fieldleaf_esp32_01",
                "timestamp": "2026-12-21T12:00:00Z",
                "temperature_c": 25.4,
                "humidity_percent": 60.0,
                "light_lux": 350.0,
            }
        )
        with patch.dict(os.environ, {}, clear=True):
            ok = parse_serial_ndjson_line(valid_frame)
            self.assertTrue(ok.ok)
            self.assertEqual(ok.state, HardwareState.PHYSICAL)
            self.assertEqual(ok.source_label, "physical")
            assert ok.reading is not None
            self.assertEqual(ok.reading["device_id"], "fieldleaf_esp32_01")
            self.assertTrue(any("disabled" in w.lower() for w in ok.warnings))

            # Reject oversized line
            too_long = " " * (DEFAULT_MAX_LINE_BYTES + 10)
            over = parse_serial_ndjson_line(too_long)
            self.assertFalse(over.ok)
            self.assertIn("max length", (over.error or "").lower())

            # Reject allowlist mismatch
            rogue = json.dumps(
                {
                    "device_id": "unknown_node",
                    "timestamp": "2026-12-21T12:00:00Z",
                    "temperature_c": 25.4,
                    "humidity_percent": 60.0,
                    "light_lux": 350.0,
                }
            )
            bad_id = parse_serial_ndjson_line(rogue)
            self.assertFalse(bad_id.ok)

            # Reject negative lux
            neg_lux = json.dumps(
                {
                    "device_id": "fieldleaf_esp32_01",
                    "timestamp": "2026-12-21T12:00:00Z",
                    "temperature_c": 25.4,
                    "humidity_percent": 60.0,
                    "light_lux": -10.0,
                }
            )
            bad_lux = parse_serial_ndjson_line(neg_lux)
            self.assertFalse(bad_lux.ok)

    def test_serial_bridge_optional_hmac_hook(self) -> None:
        valid_frame = json.dumps(
            {
                "device_id": "fieldleaf_esp32_01",
                "timestamp": "2026-12-21T12:00:00Z",
                "temperature_c": 24.0,
                "humidity_percent": 55.0,
                "light_lux": 250.0,
            }
        )
        secret = "phase9-ephemeral-test-secret"
        sig = hmac.new(
            secret.encode("utf-8"), valid_frame.encode("utf-8"), hashlib.sha256
        ).hexdigest()

        with patch.dict(os.environ, {DEFAULT_HMAC_ENV_VAR: secret}, clear=True):
            missing = parse_serial_ndjson_line(valid_frame, hmac_signature_hex=None)
            self.assertFalse(missing.ok)
            self.assertIn("missing_signature", missing.error or "")

            bad = parse_serial_ndjson_line(valid_frame, hmac_signature_hex="aa" * 32)
            self.assertFalse(bad.ok)
            self.assertIn("invalid_signature", bad.error or "")

            ok = parse_serial_ndjson_line(valid_frame, hmac_signature_hex=sig)
            self.assertTrue(ok.ok)

    def test_serial_bridge_non_fatal_missing_port_and_pyserial(self) -> None:
        no_port = SerialTelemetryBridge(port=None).read_once()
        self.assertFalse(no_port.ok)
        self.assertEqual(no_port.state, HardwareState.DISCONNECTED)
        self.assertEqual(no_port.source_label, "disconnected")

        with_port = SerialTelemetryBridge(port="COM99").read_once()
        self.assertFalse(with_port.ok)
        self.assertEqual(with_port.state, HardwareState.DISCONNECTED)
        self.assertIsNotNone(with_port.error)


if __name__ == "__main__":
    unittest.main()
