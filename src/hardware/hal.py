"""Hardware abstraction layer (HAL) states, strict NDJSON validators, and adapters."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple


class HardwareState(str, Enum):
    """Supported hardware connectivity states."""

    DISCONNECTED = "Disconnected"
    SIMULATED = "Simulated"
    PHYSICAL = "Physical"


STATE_SOURCE_LABELS: Dict[HardwareState, str] = {
    HardwareState.DISCONNECTED: "disconnected",
    HardwareState.SIMULATED: "simulated",
    HardwareState.PHYSICAL: "physical",
}

# Phase 2 minimal NDJSON schema (kept backward-compatible for existing tests)
REQUIRED_NDJSON_FIELDS: Tuple[str, ...] = ("timestamp", "source")
OPTIONAL_NUMERIC_FIELDS: Tuple[str, ...] = (
    "temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "light_lux",
    "battery_v",
)

# Phase 6 strict environmental telemetry NDJSON schema
TELEMETRY_REQUIRED_FIELDS: Tuple[str, ...] = (
    "device_id",
    "timestamp",
    "temperature_c",
    "humidity_percent",
    "light_lux",
)
TELEMETRY_ALLOWED_FIELDS: FrozenSet[str] = frozenset(TELEMETRY_REQUIRED_FIELDS)
DEFAULT_DEVICE_ALLOWLIST: FrozenSet[str] = frozenset(
    {"fieldleaf_esp32_01", "fieldleaf_sim_01"}
)

# Plausible physical bounds for ambient field sensor readings
TEMP_C_MIN: float = -40.0
TEMP_C_MAX: float = 85.0
HUMIDITY_PCT_MIN: float = 0.0
HUMIDITY_PCT_MAX: float = 100.0
LIGHT_LUX_MIN: float = 0.0
LIGHT_LUX_MAX: float = 200000.0


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a single NDJSON telemetry line."""

    is_valid: bool
    payload: Optional[Dict[str, Any]]
    errors: List[str]


@dataclass(frozen=True)
class TelemetryReadResult:
    """Non-fatal read result returned by Physical/Simulated/Disconnected adapters."""

    ok: bool
    state: HardwareState
    source_label: str
    reading: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


def get_source_label(state: HardwareState) -> str:
    """Return canonical lowercase source label for a HardwareState."""
    return STATE_SOURCE_LABELS[state]


def _parse_strict_iso8601(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return "Field 'timestamp' must be a non-empty ISO-8601 string"
    raw = value.strip()
    if raw.endswith("Z"):
        raw_norm = raw[:-1] + "+00:00"
    else:
        raw_norm = raw
    try:
        datetime.fromisoformat(raw_norm)
    except ValueError:
        return f"Field 'timestamp' is not valid ISO-8601: '{value}'"
    return None


def _check_finite_range(
    obj: Dict[str, Any],
    key: str,
    low: float,
    high: float,
    errors: List[str],
) -> None:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        errors.append(f"Field '{key}' must be numeric, got {type(val).__name__}")
        return
    fval = float(val)
    if not math.isfinite(fval):
        errors.append(f"Field '{key}' must be finite, got {val}")
        return
    if not (low <= fval <= high):
        errors.append(
            f"Field '{key}' out of plausible physical range [{low}, {high}]: {fval}"
        )


def validate_telemetry_ndjson_line(
    line: str,
    allowed_device_ids: Optional[FrozenSet[str]] = None,
) -> ValidationResult:
    """Strictly validate one untrusted environmental telemetry NDJSON line.

    Expected schema:
        {"device_id":"fieldleaf_esp32_01","timestamp":"ISO-8601",
         "temperature_c":25.4,"humidity_percent":60.0,"light_lux":350.0}
    """
    allowlist = (
        DEFAULT_DEVICE_ALLOWLIST
        if allowed_device_ids is None
        else frozenset(allowed_device_ids)
    )
    if not isinstance(line, str):
        return ValidationResult(False, None, ["NDJSON input must be a string"])
    stripped = line.strip()
    if not stripped:
        return ValidationResult(False, None, ["Empty NDJSON line"])
    if "\n" in stripped or "\r" in stripped:
        return ValidationResult(False, None, ["NDJSON frame must be a single line"])

    try:
        obj = json.loads(
            stripped,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Non-finite JSON constant: {c}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        return ValidationResult(False, None, [f"Invalid JSON: {exc}"])

    if not isinstance(obj, dict):
        return ValidationResult(False, None, ["NDJSON frame must decode to a JSON object"])

    errors: List[str] = []
    unexpected = sorted(set(obj.keys()) - TELEMETRY_ALLOWED_FIELDS)
    if unexpected:
        errors.append(f"Unexpected fields: {unexpected}")

    for key in TELEMETRY_REQUIRED_FIELDS:
        if key not in obj or obj[key] is None or obj[key] == "":
            errors.append(f"Missing required field: '{key}'")

    if "device_id" in obj and obj["device_id"] is not None and obj["device_id"] != "":
        dev_id = obj["device_id"]
        if not isinstance(dev_id, str):
            errors.append(f"Field 'device_id' must be a string, got {type(dev_id).__name__}")
        elif dev_id not in allowlist:
            errors.append(
                f"Device ID '{dev_id}' is not in allowlist: {sorted(allowlist)}"
            )

    if "timestamp" in obj and obj["timestamp"] is not None and obj["timestamp"] != "":
        ts_err = _parse_strict_iso8601(obj["timestamp"])
        if ts_err is not None:
            errors.append(ts_err)

    if "temperature_c" in obj and obj["temperature_c"] is not None:
        _check_finite_range(obj, "temperature_c", TEMP_C_MIN, TEMP_C_MAX, errors)
    if "humidity_percent" in obj and obj["humidity_percent"] is not None:
        _check_finite_range(
            obj, "humidity_percent", HUMIDITY_PCT_MIN, HUMIDITY_PCT_MAX, errors
        )
    if "light_lux" in obj and obj["light_lux"] is not None:
        _check_finite_range(obj, "light_lux", LIGHT_LUX_MIN, LIGHT_LUX_MAX, errors)

    if errors:
        return ValidationResult(False, None, errors)

    clean_payload: Dict[str, Any] = {
        "device_id": str(obj["device_id"]),
        "timestamp": str(obj["timestamp"]),
        "temperature_c": float(obj["temperature_c"]),
        "humidity_percent": float(obj["humidity_percent"]),
        "light_lux": float(obj["light_lux"]),
    }
    return ValidationResult(True, clean_payload, [])


def validate_ndjson_line(line: str) -> ValidationResult:
    """Validate one Phase 2 NDJSON telemetry line without raising."""
    stripped = line.strip()
    if not stripped:
        return ValidationResult(False, None, ["Empty NDJSON line"])
    if "\n" in stripped or "\r" in stripped:
        return ValidationResult(False, None, ["NDJSON frame must be a single line"])

    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return ValidationResult(False, None, [f"Invalid JSON: {exc.msg}"])

    if not isinstance(obj, dict):
        return ValidationResult(False, None, ["NDJSON frame must decode to a JSON object"])

    errors: List[str] = []
    for key in REQUIRED_NDJSON_FIELDS:
        if key not in obj or obj[key] is None or obj[key] == "":
            errors.append(f"Missing required field: '{key}'")

    for key in OPTIONAL_NUMERIC_FIELDS:
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"Field '{key}' must be numeric, got {type(val).__name__}")

    if "state" in obj and obj["state"] is not None:
        valid_states = {s.value for s in HardwareState}
        if obj["state"] not in valid_states:
            errors.append(
                f"Invalid state '{obj['state']}'. Expected one of: {sorted(valid_states)}"
            )

    return ValidationResult(len(errors) == 0, obj if not errors else None, errors)


class PhysicalSerialAdapter:
    """Non-fatal stub for future ESP32 USB-serial telemetry (never hangs)."""

    def __init__(self, port: Optional[str] = None, baudrate: int = 115200) -> None:
        self.port = (port or "").strip()
        self.baudrate = int(baudrate)

    def read_once(self) -> TelemetryReadResult:
        if not self.port:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.DISCONNECTED,
                source_label=get_source_label(HardwareState.DISCONNECTED),
                error="Physical serial port not configured (no hardware attached).",
            )
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.DISCONNECTED,
                source_label=get_source_label(HardwareState.DISCONNECTED),
                error=(
                    f"pyserial is not installed; cannot open port '{self.port}'. "
                    "Physical telemetry remains unavailable."
                ),
            )

        # Non-blocking safe open attempt when pyserial is installed
        try:
            with serial.Serial(self.port, baudrate=self.baudrate, timeout=0.5) as conn:
                raw_line = conn.readline().decode("utf-8", errors="replace").strip()
        except Exception as exc:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.DISCONNECTED,
                source_label=get_source_label(HardwareState.DISCONNECTED),
                error=f"Physical serial port '{self.port}' unavailable: {exc}",
            )

        check = validate_telemetry_ndjson_line(raw_line)
        if not check.is_valid:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.PHYSICAL,
                source_label=get_source_label(HardwareState.PHYSICAL),
                error="; ".join(check.errors),
            )
        return TelemetryReadResult(
            ok=True,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            reading=check.payload,
        )


class HardwareAdapter:
    """State holder for Disconnected / Simulated / Physical HAL modes."""

    def __init__(self, initial_state: HardwareState = HardwareState.DISCONNECTED) -> None:
        if not isinstance(initial_state, HardwareState):
            raise ValueError(f"Expected HardwareState, got {type(initial_state).__name__}")
        self._state: HardwareState = initial_state

    @property
    def state(self) -> HardwareState:
        return self._state

    @property
    def source_label(self) -> str:
        return get_source_label(self._state)

    def set_state(self, new_state: HardwareState) -> None:
        if not isinstance(new_state, HardwareState):
            raise ValueError(f"Expected HardwareState, got {type(new_state).__name__}")
        self._state = new_state

    def parse_frame(self, line: str) -> ValidationResult:
        return validate_ndjson_line(line)

    def parse_telemetry_frame(
        self,
        line: str,
        allowed_device_ids: Optional[FrozenSet[str]] = None,
    ) -> ValidationResult:
        return validate_telemetry_ndjson_line(
            line, allowed_device_ids=allowed_device_ids
        )
