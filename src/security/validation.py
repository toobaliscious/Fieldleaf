"""Reusable input, path, sensor-auth, and CSV-export security helpers (PHASE 8)."""

from dataclasses import dataclass
import hashlib
import hmac
import io
import os
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, Optional, Sequence, Tuple, Union

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS: FrozenSet[str] = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_MAX_IMAGE_BYTES: int = 20 * 1024 * 1024  # 20 MB
DEFAULT_MAX_IMAGE_PIXELS: int = 40_000_000  # 40 MP decompression-bomb guard
DEFAULT_DEVICE_ALLOWLIST: FrozenSet[str] = frozenset(
    {"fieldleaf_esp32_01", "fieldleaf_sim_01"}
)
DEFAULT_HMAC_ENV_VAR: str = "FIELDLEAF_SENSOR_HMAC_SECRET"
_FORMULA_PREFIXES: Tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class ValidatedImageResult:
    """Result of validating and safely decoding an uploaded leaf image."""

    ok: bool
    image: Optional[Image.Image] = None
    error: Optional[str] = None
    byte_size: int = 0
    width: int = 0
    height: int = 0
    filename: str = ""


@dataclass(frozen=True)
class AuthVerificationResult:
    """Outcome of optional sensor HMAC-SHA256 verification hook."""

    status: str  # "disabled_no_secret_configured" | "verified" | "invalid_signature" | "missing_signature"
    verified: bool
    required: bool
    detail: str


def _read_upload_bytes(uploaded_file: Any, max_bytes: int) -> Tuple[bytes, str]:
    """Read raw bytes and optional filename from a file-like object or raw bytes."""
    filename = str(getattr(uploaded_file, "name", "") or "")
    if isinstance(uploaded_file, (bytes, bytearray)):
        return bytes(uploaded_file), filename
    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
        return bytes(data), filename
    if hasattr(uploaded_file, "read"):
        pos = None
        if hasattr(uploaded_file, "tell"):
            try:
                pos = uploaded_file.tell()
            except OSError:
                pos = None
        data = uploaded_file.read(max_bytes + 1)
        if pos is not None and hasattr(uploaded_file, "seek"):
            try:
                uploaded_file.seek(pos)
            except OSError:
                pass
        return bytes(data), filename
    raise TypeError(
        f"Unsupported upload object type: {type(uploaded_file).__name__}"
    )


def validate_and_load_uploaded_image(
    uploaded_file: Any,
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    allowed_extensions: FrozenSet[str] = ALLOWED_IMAGE_EXTENSIONS,
) -> ValidatedImageResult:
    """Validate uploaded image extension, size, integrity, pixel bounds, and EXIF RGB load."""
    try:
        raw_bytes, filename = _read_upload_bytes(uploaded_file, max_bytes=max_bytes)
    except Exception as exc:
        return ValidatedImageResult(False, error=f"Could not read upload: {exc}")

    if filename:
        ext = Path(filename).suffix.lower()
        if ext not in allowed_extensions:
            return ValidatedImageResult(
                False,
                error=(
                    f"Unsupported image extension '{ext or '<none>'}'. "
                    f"Allowed: {sorted(allowed_extensions)}"
                ),
                byte_size=len(raw_bytes),
                filename=filename,
            )

    if not raw_bytes:
        return ValidatedImageResult(
            False,
            error="Uploaded image payload is empty.",
            byte_size=0,
            filename=filename,
        )

    if len(raw_bytes) > max_bytes:
        return ValidatedImageResult(
            False,
            error=(
                f"Uploaded image exceeds max allowed size "
                f"({len(raw_bytes)} > {max_bytes} bytes)."
            ),
            byte_size=len(raw_bytes),
            filename=filename,
        )

    # First pass: verify image container and enforce pixel-count guard
    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im_check:
            width, height = im_check.size
            if width <= 0 or height <= 0:
                return ValidatedImageResult(
                    False,
                    error="Invalid image dimensions.",
                    byte_size=len(raw_bytes),
                    filename=filename,
                )
            if width * height > max_pixels:
                return ValidatedImageResult(
                    False,
                    error=(
                        f"Image exceeds max pixel limit ({width * height} > {max_pixels} pixels; "
                        "decompression-bomb guard triggered)."
                    ),
                    byte_size=len(raw_bytes),
                    width=width,
                    height=height,
                    filename=filename,
                )
            im_check.verify()

        # Second pass: safely load raster with EXIF orientation and convert to RGB
        with Image.open(io.BytesIO(raw_bytes)) as im_load:
            rgb_image = ImageOps.exif_transpose(im_load).convert("RGB")
            rgb_w, rgb_h = rgb_image.size
        return ValidatedImageResult(
            ok=True,
            image=rgb_image,
            byte_size=len(raw_bytes),
            width=rgb_w,
            height=rgb_h,
            filename=filename,
        )
    except Image.DecompressionBombError as exc:
        return ValidatedImageResult(
            False,
            error=f"Decompression-bomb guard rejected image: {exc}",
            byte_size=len(raw_bytes),
            filename=filename,
        )
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return ValidatedImageResult(
            False,
            error=f"Corrupt or invalid image file: {exc}",
            byte_size=len(raw_bytes),
            filename=filename,
        )
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels


def resolve_safe_path(
    candidate: Union[Path, str],
    allowed_roots: Sequence[Union[Path, str]],
) -> Path:
    """Resolve `candidate` and verify it remains within one of `allowed_roots`."""
    if not allowed_roots:
        raise ValueError("allowed_roots must contain at least one directory.")
    raw = str(candidate)
    if "\x00" in raw:
        raise ValueError("Path contains null byte.")

    resolved_candidate = Path(raw).resolve(strict=False)
    for root in allowed_roots:
        resolved_root = Path(root).resolve(strict=False)
        try:
            resolved_candidate.relative_to(resolved_root)
            return resolved_candidate
        except ValueError:
            continue

    raise ValueError(
        f"Path '{candidate}' resolves outside allowed roots: {[str(Path(r).resolve(strict=False)) for r in allowed_roots]}"
    )


def is_device_allowed(
    device_id: str,
    allowlist: Iterable[str] = DEFAULT_DEVICE_ALLOWLIST,
) -> bool:
    """Return True if `device_id` is a non-empty string in the configured allowlist."""
    if not isinstance(device_id, str) or not device_id.strip():
        return False
    return device_id.strip() in set(allowlist)


def verify_sensor_hmac_signature(
    payload_bytes: bytes,
    signature_hex: Optional[str],
    env_secret_var: str = DEFAULT_HMAC_ENV_VAR,
) -> AuthVerificationResult:
    """Optional HMAC-SHA256 verification hook for authenticated sensor telemetry.

    Reads the shared secret exclusively from `env_secret_var` in the environment
    (no hardcoded secrets). When unset, returns an explicit disabled status.
    """
    secret = os.environ.get(env_secret_var, "")
    if not secret:
        return AuthVerificationResult(
            status="disabled_no_secret_configured",
            verified=False,
            required=False,
            detail=(
                f"Optional HMAC verification is disabled because environment variable "
                f"'{env_secret_var}' is not configured."
            ),
        )

    if not signature_hex or not isinstance(signature_hex, str):
        return AuthVerificationResult(
            status="missing_signature",
            verified=False,
            required=True,
            detail="HMAC secret is configured, but no signature was provided.",
        )

    expected = hmac.new(
        secret.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).hexdigest()
    if hmac.compare_digest(expected.lower(), signature_hex.strip().lower()):
        return AuthVerificationResult(
            status="verified",
            verified=True,
            required=True,
            detail="HMAC-SHA256 signature verified.",
        )
    return AuthVerificationResult(
        status="invalid_signature",
        verified=False,
        required=True,
        detail="HMAC-SHA256 signature mismatch.",
    )


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula-injection prefixes on string cells."""
    if not isinstance(value, str):
        return value
    if value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_csv_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of `row` with formula-injection neutralization applied."""
    return {k: sanitize_csv_cell(v) for k, v in row.items()}
