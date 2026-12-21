"""Deterministic/seedable simulated environmental sensor for FieldLeaf (PHASE 6)."""

from datetime import datetime, timezone
import json
import random
from typing import Any, Dict, Optional

from src.hardware.hal import (
    HardwareState,
    TelemetryReadResult,
    get_source_label,
    validate_telemetry_ndjson_line,
)


class SimulatedEnvironmentalSensor:
    """Seedable software sensor emitting schema-valid environmental telemetry."""

    def __init__(
        self,
        seed: int = 42,
        device_id: str = "fieldleaf_sim_01",
    ) -> None:
        self.seed = int(seed)
        self.device_id = str(device_id)
        self._rng = random.Random(self.seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def read_dict(self, timestamp_iso: Optional[str] = None) -> Dict[str, Any]:
        """Generate one deterministic ambient reading in plausible field ranges."""
        ts = (
            timestamp_iso
            if timestamp_iso is not None
            else datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        return {
            "device_id": self.device_id,
            "timestamp": ts,
            "temperature_c": round(self._rng.uniform(16.0, 32.0), 2),
            "humidity_percent": round(self._rng.uniform(35.0, 85.0), 2),
            "light_lux": round(self._rng.uniform(120.0, 18000.0), 1),
        }

    def read_ndjson_line(self, timestamp_iso: Optional[str] = None) -> str:
        """Emit one newline-delimited JSON telemetry frame."""
        return json.dumps(self.read_dict(timestamp_iso=timestamp_iso))

    def read_validated(
        self, timestamp_iso: Optional[str] = None
    ) -> TelemetryReadResult:
        """Emit and strictly validate a simulated telemetry frame."""
        line = self.read_ndjson_line(timestamp_iso=timestamp_iso)
        check = validate_telemetry_ndjson_line(line)
        if not check.is_valid:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.SIMULATED,
                source_label=get_source_label(HardwareState.SIMULATED),
                error="; ".join(check.errors),
            )
        return TelemetryReadResult(
            ok=True,
            state=HardwareState.SIMULATED,
            source_label=get_source_label(HardwareState.SIMULATED),
            reading=check.payload,
        )
