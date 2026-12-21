"""Reusable bounded NDJSON serial bridge for ESP32 telemetry (PHASE 9)."""

from typing import FrozenSet, Optional

from src.hardware.hal import (
    DEFAULT_DEVICE_ALLOWLIST,
    HardwareState,
    TelemetryReadResult,
    get_source_label,
    validate_telemetry_ndjson_line,
)
from src.security.validation import (
    DEFAULT_HMAC_ENV_VAR,
    is_device_allowed,
    verify_sensor_hmac_signature,
)

DEFAULT_MAX_LINE_BYTES: int = 512


def parse_serial_ndjson_line(
    raw_line: str,
    allowed_device_ids: Optional[FrozenSet[str]] = None,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    hmac_signature_hex: Optional[str] = None,
    hmac_env_var: str = DEFAULT_HMAC_ENV_VAR,
) -> TelemetryReadResult:
    """Validate one untrusted serial NDJSON line with length, allowlist, and optional HMAC hook."""
    if not isinstance(raw_line, str):
        return TelemetryReadResult(
            ok=False,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            error="Serial NDJSON input must be a string.",
        )

    encoded = raw_line.encode("utf-8", errors="replace")
    if len(encoded) > max_line_bytes:
        return TelemetryReadResult(
            ok=False,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            error=f"Serial line exceeds bounded max length ({len(encoded)} > {max_line_bytes} bytes).",
        )

    # Optional HMAC hook: enforced ONLY when the environment secret is configured.
    auth_res = verify_sensor_hmac_signature(
        payload_bytes=raw_line.strip().encode("utf-8"),
        signature_hex=hmac_signature_hex,
        env_secret_var=hmac_env_var,
    )
    warnings = []
    if auth_res.required and not auth_res.verified:
        return TelemetryReadResult(
            ok=False,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            error=f"Sensor auth rejected ({auth_res.status}): {auth_res.detail}",
        )
    if not auth_res.required:
        warnings.append(auth_res.detail)

    allowlist = (
        DEFAULT_DEVICE_ALLOWLIST
        if allowed_device_ids is None
        else frozenset(allowed_device_ids)
    )
    check = validate_telemetry_ndjson_line(raw_line, allowed_device_ids=allowlist)
    if not check.is_valid or check.payload is None:
        return TelemetryReadResult(
            ok=False,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            error="; ".join(check.errors),
            warnings=warnings,
        )

    if not is_device_allowed(check.payload["device_id"], allowlist=allowlist):
        return TelemetryReadResult(
            ok=False,
            state=HardwareState.PHYSICAL,
            source_label=get_source_label(HardwareState.PHYSICAL),
            error=f"Device '{check.payload['device_id']}' rejected by allowlist.",
            warnings=warnings,
        )

    return TelemetryReadResult(
        ok=True,
        state=HardwareState.PHYSICAL,
        source_label=get_source_label(HardwareState.PHYSICAL),
        reading=check.payload,
        warnings=warnings,
    )


class SerialTelemetryBridge:
    """Non-fatal USB-serial NDJSON reader using pyserial when available."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout_sec: float = 0.5,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        allowed_device_ids: Optional[FrozenSet[str]] = None,
        hmac_env_var: str = DEFAULT_HMAC_ENV_VAR,
    ) -> None:
        self.port = (port or "").strip()
        self.baudrate = int(baudrate)
        self.timeout_sec = float(timeout_sec)
        self.max_line_bytes = int(max_line_bytes)
        self.allowed_device_ids = allowed_device_ids
        self.hmac_env_var = hmac_env_var

    def read_once(self) -> TelemetryReadResult:
        """Read and validate one line from serial port without hanging or raising."""
        if not self.port:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.DISCONNECTED,
                source_label=get_source_label(HardwareState.DISCONNECTED),
                error="Serial port not configured (no ESP32 attached).",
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

        try:
            with serial.Serial(
                self.port, baudrate=self.baudrate, timeout=self.timeout_sec
            ) as conn:
                raw_bytes = conn.readline(self.max_line_bytes + 1)
        except Exception as exc:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.DISCONNECTED,
                source_label=get_source_label(HardwareState.DISCONNECTED),
                error=f"Serial port '{self.port}' unavailable: {exc}",
            )

        if len(raw_bytes) > self.max_line_bytes:
            return TelemetryReadResult(
                ok=False,
                state=HardwareState.PHYSICAL,
                source_label=get_source_label(HardwareState.PHYSICAL),
                error=(
                    f"Serial line exceeds bounded max length "
                    f"({len(raw_bytes)} > {self.max_line_bytes} bytes)."
                ),
            )

        raw_line = raw_bytes.decode("utf-8", errors="replace").strip()
        return parse_serial_ndjson_line(
            raw_line=raw_line,
            allowed_device_ids=self.allowed_device_ids,
            max_line_bytes=self.max_line_bytes,
            hmac_env_var=self.hmac_env_var,
        )
