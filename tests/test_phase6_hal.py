"""PHASE 6 HAL, strict NDJSON validation, and simulated sensor tests."""

import json
import unittest

from src.app import dashboard
from src.hardware.hal import (
    HardwareAdapter,
    HardwareState,
    PhysicalSerialAdapter,
    get_source_label,
    validate_telemetry_ndjson_line,
)
from src.hardware.simulated_sensor import SimulatedEnvironmentalSensor


class TestPhase6HAL(unittest.TestCase):
    def test_state_source_labels_and_transitions(self) -> None:
        self.assertEqual(get_source_label(HardwareState.DISCONNECTED), "disconnected")
        self.assertEqual(get_source_label(HardwareState.SIMULATED), "simulated")
        self.assertEqual(get_source_label(HardwareState.PHYSICAL), "physical")

        adapter = HardwareAdapter()
        self.assertEqual(adapter.source_label, "disconnected")
        adapter.set_state(HardwareState.SIMULATED)
        self.assertEqual(adapter.source_label, "simulated")
        adapter.set_state(HardwareState.PHYSICAL)
        self.assertEqual(adapter.source_label, "physical")

    def test_simulated_sensor_deterministic_and_valid(self) -> None:
        s1 = SimulatedEnvironmentalSensor(seed=123)
        s2 = SimulatedEnvironmentalSensor(seed=123)
        ts = "2026-12-21T00:00:00+00:00"
        r1 = s1.read_validated(timestamp_iso=ts)
        r2 = s2.read_validated(timestamp_iso=ts)
        self.assertTrue(r1.ok)
        self.assertTrue(r2.ok)
        self.assertEqual(r1.source_label, "simulated")
        self.assertEqual(r1.reading, r2.reading)
        assert r1.reading is not None
        self.assertEqual(
            set(r1.reading.keys()),
            {"device_id", "timestamp", "temperature_c", "humidity_percent", "light_lux"},
        )

    def test_strict_ndjson_accepts_valid_esp32_frame(self) -> None:
        frame = json.dumps(
            {
                "device_id": "fieldleaf_esp32_01",
                "timestamp": "2026-12-21T00:15:00Z",
                "temperature_c": 25.4,
                "humidity_percent": 60.0,
                "light_lux": 350.0,
            }
        )
        res = validate_telemetry_ndjson_line(frame)
        self.assertTrue(res.is_valid)
        self.assertEqual(res.errors, [])
        assert res.payload is not None
        self.assertEqual(res.payload["device_id"], "fieldleaf_esp32_01")

    def test_strict_ndjson_rejects_untrusted_inputs(self) -> None:
        base = {
            "device_id": "fieldleaf_esp32_01",
            "timestamp": "2026-12-21T00:15:00Z",
            "temperature_c": 25.4,
            "humidity_percent": 60.0,
            "light_lux": 350.0,
        }
        # Malformed JSON
        self.assertFalse(validate_telemetry_ndjson_line("{bad").is_valid)
        # Non-finite JSON constants
        self.assertFalse(
            validate_telemetry_ndjson_line(
                '{"device_id":"fieldleaf_esp32_01","timestamp":"2026-12-21T00:15:00Z",'
                '"temperature_c":NaN,"humidity_percent":60.0,"light_lux":350.0}'
            ).is_valid
        )
        self.assertFalse(
            validate_telemetry_ndjson_line(
                '{"device_id":"fieldleaf_esp32_01","timestamp":"2026-12-21T00:15:00Z",'
                '"temperature_c":25.0,"humidity_percent":60.0,"light_lux":Infinity}'
            ).is_valid
        )
        # Wrong device identity / allowlist mismatch
        bad_id = dict(base, device_id="rogue_device_99")
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(bad_id)).is_valid)
        # Unexpected extra key
        extra_key = dict(base, extra_field="inject")
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(extra_key)).is_valid)
        # Out-of-range physical values
        neg_lux = dict(base, light_lux=-5.0)
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(neg_lux)).is_valid)
        bad_hum = dict(base, humidity_percent=120.0)
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(bad_hum)).is_valid)
        bad_temp = dict(base, temperature_c=150.0)
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(bad_temp)).is_valid)
        # Wrong type (boolean masquerading as int)
        bool_temp = dict(base, temperature_c=True)
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(bool_temp)).is_valid)
        # Invalid timestamp
        bad_ts = dict(base, timestamp="not-a-timestamp")
        self.assertFalse(validate_telemetry_ndjson_line(json.dumps(bad_ts)).is_valid)

    def test_physical_adapter_non_fatal_when_unavailable(self) -> None:
        empty_port = PhysicalSerialAdapter(port=None).read_once()
        self.assertFalse(empty_port.ok)
        self.assertEqual(empty_port.state, HardwareState.DISCONNECTED)
        self.assertEqual(empty_port.source_label, "disconnected")
        self.assertIsNotNone(empty_port.error)

        missing_port = PhysicalSerialAdapter(port="COM99").read_once()
        self.assertFalse(missing_port.ok)
        self.assertEqual(missing_port.state, HardwareState.DISCONNECTED)
        self.assertIsNotNone(missing_port.error)

    def test_dashboard_telemetry_helper_wiring(self) -> None:
        sim = dashboard.read_environmental_telemetry(HardwareState.SIMULATED, seed=7)
        self.assertTrue(sim.ok)
        self.assertEqual(sim.source_label, "simulated")
        disc = dashboard.read_environmental_telemetry(HardwareState.DISCONNECTED)
        self.assertFalse(disc.ok)
        self.assertEqual(disc.source_label, "disconnected")
        phys = dashboard.read_environmental_telemetry(HardwareState.PHYSICAL, serial_port="")
        self.assertFalse(phys.ok)
        self.assertEqual(phys.source_label, "disconnected")


if __name__ == "__main__":
    unittest.main()
