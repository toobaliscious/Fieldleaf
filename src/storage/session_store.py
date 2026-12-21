"""Session storage interface and SQLiteSessionStore implementation (PHASE 7)."""

from abc import ABC, abstractmethod
from contextlib import closing
import csv
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from src import config
from src.security.validation import sanitize_csv_row

ALLOWED_SENSOR_SOURCE_LABELS: Tuple[str, ...] = (
    "disconnected",
    "simulated",
    "physical",
)
DEFAULT_SQLITE_PATH: Path = (
    config.OUTPUTS_DIR / "session_logs" / "fieldleaf_sessions.sqlite3"
)
DEFAULT_CSV_PATH: Path = (
    config.OUTPUTS_DIR / "session_logs" / "fieldleaf_session_log.csv"
)

SESSION_COLUMNS: Tuple[str, ...] = (
    "record_id",
    "timestamp_utc",
    "sample_id",
    "sensor_source_label",
    "device_id",
    "temperature_c",
    "humidity_percent",
    "light_lux",
    "model_version",
    "config_status",
    "predicted_class",
    "confidence",
    "inference_time_ms",
    "low_confidence_warning",
    "notes",
    "confirmed_ground_truth",
)


def validate_ground_truth_label(value: Optional[str]) -> Optional[str]:
    """Validate optional researcher-confirmed ground truth (never auto-populated)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"confirmed_ground_truth must be str or None, got {type(value).__name__}"
        )
    cleaned = value.strip()
    if cleaned == "":
        return None
    if cleaned not in config.CLASSES:
        raise ValueError(
            f"Invalid confirmed_ground_truth '{cleaned}'. "
            f"Allowed values: {list(config.CLASSES)} or empty/None."
        )
    return cleaned


def validate_sensor_source_label(value: Any) -> str:
    """Validate sensor_source_label against the canonical HAL source labels."""
    label = str(value or "disconnected").strip().lower()
    if label not in ALLOWED_SENSOR_SOURCE_LABELS:
        raise ValueError(
            f"Invalid sensor_source_label '{label}'. "
            f"Expected one of: {list(ALLOWED_SENSOR_SOURCE_LABELS)}"
        )
    return label


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"Expected numeric value or None, got bool ({value})")
    return float(value)


class SessionStore(ABC):
    """Abstract session persistence interface."""

    @abstractmethod
    def save_record(self, record: Dict[str, Any]) -> str:
        """Persist a single inference/telemetry record and return its ID."""
        raise NotImplementedError("Subclasses must implement save_record.")

    @abstractmethod
    def list_records(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent stored records."""
        raise NotImplementedError("Subclasses must implement list_records.")


class SQLiteSessionStore(SessionStore):
    """Parameterized SQLite session store with CSV export."""

    def __init__(self, db_path: Union[Path, str] = DEFAULT_SQLITE_PATH) -> None:
        self.db_path: Path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_records (
                    record_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    sample_id TEXT NOT NULL DEFAULT '',
                    sensor_source_label TEXT NOT NULL CHECK (
                        sensor_source_label IN ('disconnected', 'simulated', 'physical')
                    ),
                    device_id TEXT NOT NULL DEFAULT '',
                    temperature_c REAL,
                    humidity_percent REAL,
                    light_lux REAL,
                    model_version TEXT NOT NULL DEFAULT '',
                    config_status TEXT NOT NULL DEFAULT '',
                    predicted_class TEXT NOT NULL DEFAULT '',
                    confidence REAL,
                    inference_time_ms REAL,
                    low_confidence_warning INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    confirmed_ground_truth TEXT
                )
                """
            )
            conn.commit()

    def save_record(self, record: Dict[str, Any]) -> str:
        """Persist a record using parameterized SQL and return record_id."""
        record_id = str(record.get("record_id") or uuid.uuid4().hex)
        timestamp_utc = str(
            record.get("timestamp_utc")
            or datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        sample_id = str(record.get("sample_id") or "").strip()
        sensor_source_label = validate_sensor_source_label(
            record.get("sensor_source_label", "disconnected")
        )
        device_id = str(record.get("device_id") or "").strip()
        temperature_c = _optional_float(record.get("temperature_c"))
        humidity_percent = _optional_float(record.get("humidity_percent"))
        light_lux = _optional_float(record.get("light_lux"))
        model_version = str(record.get("model_version") or "").strip()
        config_status = str(record.get("config_status") or "").strip()
        predicted_class = str(record.get("predicted_class") or "").strip()
        confidence = _optional_float(record.get("confidence"))
        inference_time_ms = _optional_float(record.get("inference_time_ms"))
        low_conf_int = 1 if bool(record.get("low_confidence_warning", False)) else 0
        notes = str(record.get("notes") or "").strip()
        # Strictly manual: defaults to NULL when omitted or empty string.
        confirmed_ground_truth = validate_ground_truth_label(
            record.get("confirmed_ground_truth")
        )

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO session_records (
                    record_id, timestamp_utc, sample_id, sensor_source_label,
                    device_id, temperature_c, humidity_percent, light_lux,
                    model_version, config_status, predicted_class, confidence,
                    inference_time_ms, low_confidence_warning, notes,
                    confirmed_ground_truth
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    timestamp_utc,
                    sample_id,
                    sensor_source_label,
                    device_id,
                    temperature_c,
                    humidity_percent,
                    light_lux,
                    model_version,
                    config_status,
                    predicted_class,
                    confidence,
                    inference_time_ms,
                    low_conf_int,
                    notes,
                    confirmed_ground_truth,
                ),
            )
            conn.commit()
        return record_id

    def update_ground_truth(
        self,
        record_id: str,
        confirmed_ground_truth: Optional[str],
        notes: Optional[str] = None,
    ) -> bool:
        """Update researcher-confirmed ground truth (and optional notes) for a record."""
        validated_gt = validate_ground_truth_label(confirmed_ground_truth)
        with closing(self._connect()) as conn:
            if notes is None:
                cur = conn.execute(
                    """
                    UPDATE session_records
                    SET confirmed_ground_truth = ?
                    WHERE record_id = ?
                    """,
                    (validated_gt, str(record_id)),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE session_records
                    SET confirmed_ground_truth = ?, notes = ?
                    WHERE record_id = ?
                    """,
                    (validated_gt, str(notes).strip(), str(record_id)),
                )
            conn.commit()
            return cur.rowcount > 0

    def list_records(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent stored records ordered newest first."""
        safe_limit = max(1, int(limit))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    record_id, timestamp_utc, sample_id, sensor_source_label,
                    device_id, temperature_c, humidity_percent, light_lux,
                    model_version, config_status, predicted_class, confidence,
                    inference_time_ms, low_confidence_warning, notes,
                    confirmed_ground_truth
                FROM session_records
                ORDER BY timestamp_utc DESC, rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["low_confidence_warning"] = bool(item["low_confidence_warning"])
            out.append(item)
        return out

    def export_csv(self, csv_path: Union[Path, str] = DEFAULT_CSV_PATH) -> Path:
        """Export all persisted session records to CSV via csv.DictWriter."""
        target = Path(csv_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT
                    record_id, timestamp_utc, sample_id, sensor_source_label,
                    device_id, temperature_c, humidity_percent, light_lux,
                    model_version, config_status, predicted_class, confidence,
                    inference_time_ms, low_confidence_warning, notes,
                    confirmed_ground_truth
                FROM session_records
                ORDER BY timestamp_utc ASC, rowid ASC
                """
            ).fetchall()
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(SESSION_COLUMNS))
            writer.writeheader()
            for row in rows:
                item = dict(row)
                item["low_confidence_warning"] = bool(item["low_confidence_warning"])
                writer.writerow(sanitize_csv_row(item))
        return target
