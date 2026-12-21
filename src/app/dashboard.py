"""FieldLeaf local Streamlit research dashboard (PHASE 4).

This module keeps all pure helper logic importable even when Streamlit, pandas,
or Plotly are not yet installed in the active virtual environment.
"""

import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch

from src import config
from src.auth.auth_store import (
    ALLOWED_SIGNUP_ROLES,
    AuthenticatedUser,
    DEFAULT_AUTH_DB_PATH,
    SQLiteAuthStore,
    has_permission,
)
from src.hardware.hal import (
    HardwareAdapter,
    HardwareState,
    PhysicalSerialAdapter,
    TelemetryReadResult,
    get_source_label,
)
from src.hardware.simulated_sensor import SimulatedEnvironmentalSensor
from src.inference.comparator import (
    compare_models_on_pil,
    format_comparison_delta_rows,
)
from src.inference.ood import ABSTENTION_LABEL, ABSTENTION_MESSAGE
from src.inference.predictor import (
    CONFIDENCE_THRESHOLD_NOTE,
    DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    PredictionResult,
    TorchMobileNetV3Predictor,
)
from src.models.checkpoint_loader import ModelLoadMetadata, inspect_model_artifacts
from src.security.validation import (
    sanitize_csv_row,
    validate_and_load_uploaded_image,
)
from src.storage.session_store import (
    DEFAULT_CSV_PATH,
    DEFAULT_SQLITE_PATH,
    SQLiteSessionStore,
)

EXPERIMENT_LABELS: Dict[str, str] = {
    config.EXP_A_NAME: "Exp A — Ordinary Augmentation (exp_a_ordinary_aug)",
    config.EXP_B_NAME: "Exp B — Illumination & BG Augmentation (exp_b_illum_bg_aug)",
}

GROUND_TRUTH_OPTIONS: Tuple[str, ...] = ("",) + config.CLASSES

SCOPE_DISCLAIMER: str = (
    "Species classification ONLY (5 winter leafy vegetables: Purslane, Radish Leaves, "
    "Red Amaranth, Spinach, Sweet Pumpkin Leaves). No disease diagnosis, plant health grading, "
    "or edibility claims are supported. Edge hardware (ESP32) does NOT run MobileNetV3-Small; "
    "inference executes locally on the host workstation."
)

HISTORY_COLUMNS: Tuple[str, ...] = (
    "timestamp_utc",
    "sample_id",
    "manual_lux",
    "experiment",
    "model_version",
    "config_status",
    "device",
    "predicted_class",
    "confidence",
    "low_confidence_warning",
    "confidence_threshold_note",
    "inference_time_ms",
    "researcher_ground_truth",
    "hardware_state",
)


def find_comparison_json() -> Optional[Any]:
    """Locate comparison_exp_a_vs_exp_b.json under project outputs or root if present."""
    candidates = [
        config.OUTPUTS_DIR / "experiments_seed42" / "comparison_exp_a_vs_exp_b.json",
        config.OUTPUTS_DIR / "comparison_exp_a_vs_exp_b.json",
        config.LOCAL_RUNS_DIR / "comparison_exp_a_vs_exp_b.json",
        config.PROJECT_ROOT / "comparison_exp_a_vs_exp_b.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def get_fyp_overview_facts() -> Dict[str, str]:
    """Return structured FYP overview facts and honest scope/evidence caveats."""
    multi_seed_path = config.OUTPUTS_DIR / "experiments_seed42" / "multi_seed_summary.json"
    multi_seed_status = (
        f"Available: `{multi_seed_path.name}`"
        if multi_seed_path.is_file()
        else "Pending: `multi_seed_summary.json` is absent (not fabricated)."
    )
    return {
        "title": "FieldLeaf — 5-Class Winter Leafy Vegetable Species Classification",
        "rq": (
            "How does illumination- and background-focused augmentation (Exp B) compare "
            "with standard augmentation (Exp A) using MobileNetV3-Small on winter leafy "
            "vegetables, especially Spinacia oleracea L. (Spinach)?"
        ),
        "scope": (
            "5-class species classification ONLY (Purslane, Radish Leaves, Red Amaranth, "
            "Spinach, Sweet Pumpkin Leaves). No disease, health grading, or edibility claims."
        ),
        "species_note": (
            "Taxonomy note: Target Spinach class is true spinach (Spinacia oleracea L.), "
            "distinct from Malabar spinach (Basella alba)."
        ),
        "hardware_note": (
            "Laptop-only inference: MobileNetV3-Small runs on CPU/CUDA locally. "
            "ESP32 does NOT run MobileNetV3-Small (ambient telemetry bench prep only)."
        ),
        "baseline_caveat": (
            "Single-split seed=42 validation reached a val_macro_f1=1.0000 ceiling; "
            "no automatic winner is claimed."
        ),
        "multi_seed_status": multi_seed_status,
    }


def get_dataset_sample_thumbnails(
    max_per_class: int = 1,
    raw_dir: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Return up to `max_per_class` real sample image paths per class without fabricating."""
    base_dir = config.EXTRACTED_RAW_DIR if raw_dir is None else Path(raw_dir)
    if not base_dir.is_dir():
        return []
    allowed_exts = {".jpg", ".jpeg", ".png"}
    items: List[Dict[str, str]] = []
    for cls_name in config.CLASSES:
        cls_dir = base_dir / cls_name
        if not cls_dir.is_dir():
            continue
        files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts
        )
        for fp in files[: max(1, int(max_per_class))]:
            items.append({"class": cls_name, "name": fp.name, "path": str(fp)})
    return items


def find_calibration_json() -> Optional[Any]:
    """Locate calibration_and_bootstrap_seed42.json under outputs/experiments_seed42."""
    candidate = config.OUTPUTS_DIR / "experiments_seed42" / "calibration_and_bootstrap_seed42.json"
    return candidate if candidate.is_file() else None


def load_calibration_summary() -> Optional[Dict[str, Any]]:
    """Read-only loader for calibration_and_bootstrap_seed42.json (never modifies thresholds)."""
    cal_path = find_calibration_json()
    if cal_path is None:
        return None
    try:
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return raw
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def get_seed42_reference_note() -> str:
    """Return read-only seed=42 reference caveat and comparison JSON status."""
    cmp_path = find_comparison_json()
    cmp_status = (
        f"Found `{cmp_path}`."
        if cmp_path is not None
        else "Missing: `comparison_exp_a_vs_exp_b.json` is not present under `H:\\FieldLeaf_FYP\\` or `outputs\\` (multi-seed JSONs also absent)."
    )
    return (
        "Read-only seed=42 reference note: reported single-split validation saturation "
        "(`val_macro_f1=1.0000` ceiling caveat) does NOT establish cross-field generalization; "
        "multi-seed and external-field evaluation remain required. "
        f"Comparison artifact status: {cmp_status}"
    )


def get_device_options() -> List[str]:
    """Return available inference devices with CPU as default."""
    options = ["cpu"]
    if torch.cuda.is_available():
        options.append("cuda")
    return options


def get_hardware_badge_text(state: HardwareState) -> str:
    """Return a clear display label for the current HAL connectivity state."""
    return f"Hardware Status: {state.value}"


def read_environmental_telemetry(
    state: HardwareState,
    seed: int = 42,
    serial_port: Optional[str] = None,
) -> TelemetryReadResult:
    """Read telemetry non-fatally based on the selected HAL state."""
    if state == HardwareState.SIMULATED:
        return SimulatedEnvironmentalSensor(seed=seed).read_validated()
    if state == HardwareState.PHYSICAL:
        return PhysicalSerialAdapter(port=serial_port).read_once()
    return TelemetryReadResult(
        ok=False,
        state=HardwareState.DISCONNECTED,
        source_label=get_source_label(HardwareState.DISCONNECTED),
        error="Hardware is disconnected.",
    )


def get_config_warning_banner(meta: ModelLoadMetadata) -> Optional[str]:
    """Return a non-blocking warning message if model_config.json is missing/invalid."""
    if meta.config_status == "missing_config_pending_export":
        return (
            f"Warning: model_config.json is missing for '{meta.experiment}' "
            f"({meta.config_path}). Status: {meta.config_status}. "
            "Pending authentic Colab export — NOT fabricated on disk. "
            "Running with in-memory canonical defaults."
        )
    if meta.config_status == "invalid_config":
        return (
            f"Warning: model_config.json for '{meta.experiment}' could not be parsed. "
            "Using in-memory canonical defaults."
        )
    return None


def get_probability_rows(result: PredictionResult) -> List[Dict[str, Any]]:
    """Return all 5 class probabilities in canonical order for charts/tables."""
    rows: List[Dict[str, Any]] = []
    for cls_name in config.CLASSES:
        prob = float(result.probabilities.get(cls_name, 0.0))
        rows.append(
            {
                "class": cls_name,
                "probability": prob,
                "probability_pct": round(prob * 100.0, 2),
            }
        )
    return rows


def build_history_row(
    result: PredictionResult,
    sample_id: str = "",
    manual_lux: Optional[float] = None,
    device: str = "cpu",
    researcher_ground_truth: Optional[str] = None,
    hardware_state: HardwareState = HardwareState.DISCONNECTED,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one session-history record keeping ground truth strictly manual."""
    ts = (
        timestamp_utc
        if timestamp_utc is not None
        else datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    gt_clean = (
        researcher_ground_truth.strip()
        if isinstance(researcher_ground_truth, str)
        else ""
    )
    return {
        "timestamp_utc": ts,
        "sample_id": sample_id.strip(),
        "manual_lux": "" if manual_lux is None else float(manual_lux),
        "experiment": result.experiment,
        "model_version": result.model_version,
        "config_status": result.config_status,
        "device": device,
        "predicted_class": result.predicted_class,
        "confidence": round(float(result.confidence), 6),
        "low_confidence_warning": bool(result.low_confidence_warning),
        "confidence_threshold_note": result.confidence_threshold_note,
        "inference_time_ms": round(float(result.inference_time_ms), 2),
        # Strictly manual; never auto-filled from result.predicted_class
        "researcher_ground_truth": gt_clean,
        "hardware_state": hardware_state.value,
    }


def format_history_csv(rows: Sequence[Dict[str, Any]]) -> str:
    """Serialize in-session prediction history rows to CSV without pandas."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(HISTORY_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(sanitize_csv_row(row))
    return buf.getvalue()


def _load_predictor(experiment: str, device: str) -> TorchMobileNetV3Predictor:
    """Load predictor safely without fabricating missing exp_b config."""
    require_cfg = experiment == config.EXP_A_NAME
    return TorchMobileNetV3Predictor.from_experiment(
        experiment=experiment,
        device=device,
        require_config=require_cfg,
        low_confidence_threshold=DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    )


_CUSTOM_CSS: str = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

  /* Obsidian Canopy Design Tokens */
  :root {
    --oc-bg: #07110E;
    --oc-surface: #101D18;
    --oc-surface-2: #172820;
    --oc-input: #0B1612;
    --oc-accent: #A3E635;
    --oc-accent-dim: rgba(163, 230, 53, 0.12);
    --oc-cyan: #39D6B0;
    --oc-cyan-dim: rgba(57, 214, 176, 0.12);
    --oc-text: #F0F5F1;
    --oc-muted: #9AAFA3;
    --oc-border: #263B30;
    --oc-border-strong: #325041;
  }

  /* Hide non-essential Streamlit chrome without hiding errors or alerts */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  header[data-testid="stHeader"] {
    background: rgba(7, 17, 14, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(38, 59, 48, 0.45);
  }

  /* App canvas with layered botanical-inspired ambient gradients */
  .stApp {
    background-color: var(--oc-bg);
    background-image:
      radial-gradient(ellipse 65% 50% at 12% 10%, rgba(23, 62, 42, 0.45) 0%, transparent 65%),
      radial-gradient(ellipse 50% 45% at 88% 85%, rgba(57, 214, 176, 0.08) 0%, transparent 60%),
      radial-gradient(ellipse 40% 35% at 75% 15%, rgba(163, 230, 53, 0.05) 0%, transparent 55%),
      linear-gradient(180deg, #07110E 0%, #091511 55%, #07110E 100%);
    color: var(--oc-text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }

  /* Subtle scientific dot matrix overlay behind workspace */
  .stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image: radial-gradient(rgba(154, 175, 163, 0.07) 1px, transparent 1px);
    background-size: 28px 28px;
    mask-image: radial-gradient(ellipse 80% 75% at 50% 40%, black 25%, transparent 100%);
    -webkit-mask-image: radial-gradient(ellipse 80% 75% at 50% 40%, black 25%, transparent 100%);
    z-index: 0;
  }

  .block-container {
    position: relative;
    z-index: 1;
    padding-top: 3.5rem;
    padding-bottom: 2.6rem;
    max-width: 1220px;
  }

  /* Typography */
  h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: var(--oc-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    letter-spacing: -0.02em;
  }
  p, label, .stMarkdown, span {
    color: var(--oc-text);
  }
  code {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
    background: var(--oc-surface-2) !important;
    color: var(--oc-cyan) !important;
    border: 1px solid var(--oc-border) !important;
    border-radius: 5px;
    padding: 0.1rem 0.35rem;
    font-size: 0.82em;
  }

  /* Sidebar surface */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1612 0%, #08120E 100%) !important;
    border-right: 1px solid var(--oc-border) !important;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.3rem;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 0.48rem 0.72rem;
    transition: background-color 0.16s ease, border-color 0.16s ease;
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(23, 40, 32, 0.72);
    border-color: var(--oc-border);
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: var(--oc-accent-dim);
    border-color: rgba(163, 230, 53, 0.45);
  }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--oc-accent) !important;
    font-weight: 600 !important;
  }
  .oc-sb-card {
    background: var(--oc-surface);
    border: 1px solid var(--oc-border);
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
    margin: 0.5rem 0;
  }
  .oc-sb-label {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.66rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--oc-muted);
  }
  .oc-sb-value {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--oc-text);
    margin-top: 0.15rem;
  }
  .oc-sb-role {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    color: var(--oc-cyan);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.1rem;
  }
  .oc-status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 0.38rem;
  }
  div[data-testid="stMetricValue"] {
    color: var(--oc-text) !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
  }

  /* Primary & secondary buttons */
  button[kind="primary"],
  button[kind="primaryFormSubmit"],
  div[data-testid="stFormSubmitButton"] > button {
    background: var(--oc-accent) !important;
    color: #07110E !important;
    border: 1px solid var(--oc-accent) !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
    transition: transform 0.15s ease, box-shadow 0.2s ease, background-color 0.2s ease;
    box-shadow: 0 0 0 0 rgba(163, 230, 53, 0.0);
  }
  button[kind="primary"] *,
  button[kind="primaryFormSubmit"] *,
  div[data-testid="stFormSubmitButton"] > button *,
  div[data-testid="stFormSubmitButton"] > button p {
    color: #07110E !important;
  }
  button[kind="primary"]:hover,
  button[kind="primaryFormSubmit"]:hover,
  div[data-testid="stFormSubmitButton"] > button:hover {
    background: #B6EE57 !important;
    border-color: #B6EE57 !important;
    box-shadow: 0 6px 20px -4px rgba(163, 230, 53, 0.35) !important;
    transform: translateY(-1px);
  }
  button[kind="primary"]:disabled,
  button[kind="primaryFormSubmit"]:disabled,
  div[data-testid="stFormSubmitButton"] > button:disabled {
    background: #1C2D24 !important;
    color: #657A6E !important;
    border-color: var(--oc-border) !important;
    box-shadow: none !important;
    transform: none !important;
  }
  button[kind="primary"]:disabled *,
  button[kind="primaryFormSubmit"]:disabled *,
  div[data-testid="stFormSubmitButton"] > button:disabled * {
    color: #657A6E !important;
  }
  button[kind="secondary"] {
    background: var(--oc-surface-2) !important;
    color: var(--oc-text) !important;
    border: 1px solid var(--oc-border) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
  }
  button[kind="secondary"]:hover {
    border-color: var(--oc-border-strong) !important;
    background: #1D3329 !important;
  }

  /* Inputs & selectboxes */
  div[data-baseweb="input"] > div,
  div[data-baseweb="select"] > div,
  div[data-baseweb="base-input"] > textarea {
    background-color: var(--oc-input) !important;
    border: 1px solid var(--oc-border) !important;
    border-radius: 8px !important;
    color: var(--oc-text) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
  }
  div[data-baseweb="input"] > div:focus-within,
  div[data-baseweb="select"] > div:focus-within {
    border-color: var(--oc-accent) !important;
    box-shadow: 0 0 0 2px rgba(163, 230, 53, 0.18) !important;
  }
  div[data-baseweb="input"] input,
  div[data-baseweb="select"] span {
    color: var(--oc-text) !important;
  }

  /* Bordered containers (auth panel, cards) */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(16, 29, 24, 0.86) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--oc-border) !important;
    border-radius: 14px !important;
    box-shadow: 0 18px 45px -18px rgba(0, 0, 0, 0.65);
  }

  /* Clean minimal tabs */
  div[data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid var(--oc-border) !important;
    background: transparent !important;
  }
  button[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--oc-muted) !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 0.55rem 0.15rem !important;
    border: none !important;
    transition: color 0.15s ease;
  }
  button[data-baseweb="tab"]:hover {
    color: var(--oc-text) !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--oc-accent) !important;
  }
  div[data-baseweb="tab-highlight"] {
    background-color: var(--oc-accent) !important;
    height: 2px !important;
  }

  /* Expanders & metrics */
  div[data-testid="stExpander"] {
    background: var(--oc-surface) !important;
    border: 1px solid var(--oc-border) !important;
    border-radius: 10px !important;
  }
  div[data-testid="stMetric"] {
    background: var(--oc-surface) !important;
    border: 1px solid var(--oc-border) !important;
    border-radius: 10px !important;
    padding: 0.8rem 1rem !important;
  }
  div[data-testid="stMetricLabel"] p {
    color: var(--oc-muted) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  div[data-testid="stMetricValue"] {
    color: var(--oc-text) !important;
    font-weight: 700 !important;
  }

  /* Forms inside cards */
  div[data-testid="stForm"] {
    border: none !important;
    padding: 0.25rem 0 !important;
    background: transparent !important;
  }

  /* Divider */
  hr {
    border-color: var(--oc-border) !important;
    opacity: 0.7;
  }

  /* File uploader dark treatment */
  div[data-testid="stFileUploaderDropzone"] {
    background: var(--oc-surface) !important;
    border: 1px dashed var(--oc-border-strong) !important;
    border-radius: 12px !important;
  }

  /* Branded Hero Banner (Authenticated Shell) */
  .fl-hero {
    background: linear-gradient(125deg, #101D18 0%, #142A20 65%, #0E1F19 100%);
    color: var(--oc-text);
    padding: 1.15rem 1.45rem;
    border-radius: 14px;
    border: 1px solid var(--oc-border);
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    box-shadow: 0 12px 32px -18px rgba(0, 0, 0, 0.7);
  }
  .fl-hero-title {
    margin: 0;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--oc-text);
  }
  .fl-hero-sub {
    margin: 0.25rem 0 0 0;
    font-size: 0.85rem;
    color: var(--oc-muted);
  }
  .fl-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid var(--oc-border-strong);
    background: rgba(23, 40, 32, 0.85);
    color: var(--oc-text);
    white-space: nowrap;
  }

  /* Obsidian Canopy Welcome / Auth Left Column */
  .oc-auth-wrap {
    padding: 1.1rem 1.2rem 0.8rem 0.2rem;
    animation: ocFadeUp 0.45s ease-out both;
  }
  @keyframes ocFadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .oc-brand-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 1.7rem;
  }
  .oc-brand-name {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--oc-text);
    line-height: 1.1;
  }
  .oc-brand-tag {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--oc-cyan);
    margin-top: 0.18rem;
  }
  .oc-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    border: 1px solid rgba(57, 214, 176, 0.3);
    background: var(--oc-cyan-dim);
    color: var(--oc-cyan);
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1.1rem;
  }
  .oc-eyebrow-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--oc-accent);
    box-shadow: 0 0 8px var(--oc-accent);
  }
  .oc-headline {
    font-size: clamp(2.1rem, 3.6vw, 3.05rem);
    font-weight: 800;
    line-height: 1.09;
    letter-spacing: -0.03em;
    color: var(--oc-text);
    margin: 0 0 1.05rem 0;
  }
  .oc-headline-accent {
    color: var(--oc-accent);
  }
  .oc-lead {
    font-size: 1.0rem;
    line-height: 1.6;
    color: var(--oc-muted);
    max-width: 510px;
    margin: 0 0 1.7rem 0;
  }
  .oc-stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    max-width: 520px;
    margin-bottom: 1.35rem;
  }
  .oc-stat-cell {
    background: rgba(16, 29, 24, 0.78);
    border: 1px solid var(--oc-border);
    border-radius: 10px;
    padding: 0.78rem 0.9rem;
    transition: border-color 0.2s ease;
  }
  .oc-stat-cell:hover {
    border-color: rgba(163, 230, 53, 0.35);
  }
  .oc-stat-val {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--oc-text);
    letter-spacing: -0.02em;
  }
  .oc-stat-lbl {
    font-size: 0.74rem;
    color: var(--oc-muted);
    margin-top: 0.15rem;
  }
  .oc-auth-foot {
    font-size: 0.8rem;
    color: #7D9587;
    max-width: 520px;
    line-height: 1.5;
    border-top: 1px solid rgba(38, 59, 48, 0.7);
    padding-top: 0.9rem;
  }
  .oc-auth-panel-head {
    margin-bottom: 0.6rem;
  }
  .oc-auth-panel-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--oc-text);
    margin: 0;
  }
  .oc-auth-panel-sub {
    font-size: 0.84rem;
    color: var(--oc-muted);
    margin: 0.2rem 0 0 0;
  }

  /* Dark Card & Step Labels */
  .fl-card {
    background: var(--oc-surface);
    border: 1px solid var(--oc-border);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 10px 28px -18px rgba(0, 0, 0, 0.65);
  }
  .fl-step-label {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--oc-accent);
    margin-bottom: 0.4rem;
  }
  .fl-muted {
    color: var(--oc-muted);
    font-size: 0.84rem;
    margin-top: 0.2rem;
  }
  .fl-badge-agree {
    display: inline-block;
    padding: 0.26rem 0.75rem;
    border-radius: 999px;
    background: var(--oc-accent-dim);
    color: var(--oc-accent);
    border: 1px solid rgba(163, 230, 53, 0.4);
    font-weight: 700;
    font-size: 0.82rem;
  }
  .fl-badge-disagree {
    display: inline-block;
    padding: 0.26rem 0.75rem;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.14);
    color: #FCD34D;
    border: 1px solid rgba(245, 158, 11, 0.4);
    font-weight: 700;
    font-size: 0.82rem;
  }
  @media (max-width: 900px) {
    .oc-stat-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; }
    .oc-auth-wrap { padding-right: 0; }
  }
</style>
"""

_AUTH_BRAND_SVG: str = (
    '<svg width="40" height="40" viewBox="0 0 40 40" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="0.75" y="0.75" width="38.5" height="38.5" rx="10" fill="#101D18" stroke="#263B30" stroke-width="1.5"/>'
    '<path d="M11 29C11 18.5 18.5 11 29 11C29 21.5 21.5 29 11 29Z" fill="rgba(163,230,53,0.14)" stroke="#A3E635" stroke-width="1.6" stroke-linejoin="round"/>'
    '<path d="M12.5 27.5L26.5 13.5" stroke="#39D6B0" stroke-width="1.4" stroke-linecap="round"/>'
    '<path d="M18 22L18 16.5" stroke="#39D6B0" stroke-width="1.2" stroke-linecap="round"/>'
    '<path d="M18 22L23.5 22" stroke="#39D6B0" stroke-width="1.2" stroke-linecap="round"/>'
    '<circle cx="29" cy="11" r="2.2" fill="#A3E635"/>'
    '</svg>'
)

_FRIENDLY_EXPERIMENT_LABELS: Dict[str, str] = {
    config.EXP_A_NAME: "Model A — Standard Augmentation",
    config.EXP_B_NAME: "Model B — Illumination & Background Augmentation",
}


def run_dashboard() -> None:
    """Render the interactive FieldLeaf Streamlit research dashboard."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            "Streamlit is not installed in the active environment. "
            "Install streamlit (and optionally plotly/pandas) before launching."
        ) from exc

    try:
        import plotly.express as px  # type: ignore[import-not-found]
    except ImportError:
        px = None

    st.set_page_config(
        page_title="FieldLeaf — Leaf Species Research Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "hal_adapter" not in st.session_state:
        st.session_state["hal_adapter"] = HardwareAdapter(HardwareState.DISCONNECTED)
    if "session_store" not in st.session_state:
        st.session_state["session_store"] = SQLiteSessionStore(DEFAULT_SQLITE_PATH)
    if "auth_store" not in st.session_state:
        st.session_state["auth_store"] = SQLiteAuthStore(DEFAULT_AUTH_DB_PATH)
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = None

    adapter: HardwareAdapter = st.session_state["hal_adapter"]
    store: SQLiteSessionStore = st.session_state["session_store"]
    auth_store: SQLiteAuthStore = st.session_state["auth_store"]
    auth_user: Optional[AuthenticatedUser] = st.session_state["auth_user"]

    # ------------------------------------------------------------------
    # Authentication Gate (Local single-workstation demo access control)
    # ------------------------------------------------------------------
    if auth_user is None:
        left_auth, right_auth = st.columns([1.28, 1.0], gap="large")
        with left_auth:
            auth_hero_html = (
                '<div class="oc-auth-wrap">'
                '<div class="oc-brand-row">'
                f'{_AUTH_BRAND_SVG}'
                '<div>'
                '<div class="oc-brand-name">FieldLeaf</div>'
                '<div class="oc-brand-tag">Botanical Vision Workstation</div>'
                '</div>'
                '</div>'
                '<div class="oc-eyebrow">'
                '<span class="oc-eyebrow-dot"></span>'
                'MobileNetV3-Small &middot; Species-Only Study'
                '</div>'
                '<h1 class="oc-headline">'
                'Where Plant Vision Meets<br/>'
                '<span class="oc-headline-accent">Field Intelligence.</span>'
                '</h1>'
                '<p class="oc-lead">'
                'A local research platform for 5-class winter leafy vegetable species '
                'recognition, illumination- and background-augmentation comparison, '
                'and traceable environmental telemetry.'
                '</p>'
                '<div class="oc-stat-grid">'
                '<div class="oc-stat-cell">'
                '<div class="oc-stat-val">5 Classes</div>'
                '<div class="oc-stat-lbl">Species-only scope</div>'
                '</div>'
                '<div class="oc-stat-cell">'
                '<div class="oc-stat-val">1,344</div>'
                '<div class="oc-stat-lbl">Raw field images</div>'
                '</div>'
                '<div class="oc-stat-cell">'
                '<div class="oc-stat-val">CPU / CUDA</div>'
                '<div class="oc-stat-lbl">Local host inference</div>'
                '</div>'
                '</div>'
                '<div class="oc-auth-foot">'
                'Focused on true spinach (<em>Spinacia oleracea</em> L., distinct from <em>Basella alba</em>), '
                'Purslane, Radish Leaves, Red Amaranth, and Sweet Pumpkin Leaves. '
                'No disease, health grading, or edibility claims. ESP32 handles ambient telemetry prep only.'
                '</div>'
                '</div>'
            )
            st.markdown(auth_hero_html, unsafe_allow_html=True)

        with right_auth:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="oc-auth-panel-head">
                      <p class="oc-auth-panel-title">Access Research Workspace</p>
                      <p class="oc-auth-panel-sub">Sign in or create a local viewer or researcher account.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])
                with tab_login:
                    with st.form("fl_login_form", clear_on_submit=False):
                        login_user = st.text_input(
                            "Username",
                            placeholder="e.g., researcher_01",
                            key="login_username",
                        )
                        login_pw = st.text_input(
                            "Password",
                            type="password",
                            placeholder="Enter your password",
                            key="login_password",
                        )
                        submitted_login = st.form_submit_button(
                            "Sign In to Workspace",
                            type="primary",
                            use_container_width=True,
                        )
                        if submitted_login:
                            res = auth_store.authenticate(login_user, login_pw)
                            if res.ok and res.user is not None:
                                st.session_state["auth_user"] = res.user
                                st.rerun()
                            else:
                                st.error(res.error or "Sign in failed.")
                with tab_signup:
                    with st.form("fl_signup_form", clear_on_submit=True):
                        su_display = st.text_input(
                            "Display Name (optional)",
                            placeholder="e.g., Dr. A. Khan",
                            key="signup_display",
                        )
                        su_user = st.text_input(
                            "Username (3–32 chars)",
                            placeholder="Letters, numbers, . _ -",
                            key="signup_username",
                        )
                        su_pw = st.text_input(
                            "Password (min 8 chars)",
                            type="password",
                            placeholder="At least 8 characters",
                            key="signup_password",
                        )
                        su_role = st.selectbox(
                            "Workspace Role",
                            options=list(ALLOWED_SIGNUP_ROLES),
                            index=1,
                            format_func=lambda r: (
                                "Researcher — logging, ground truth & CSV export"
                                if r == "researcher"
                                else "Viewer — read-only exploration"
                            ),
                            key="signup_role",
                        )
                        submitted_su = st.form_submit_button(
                            "Create Local Account",
                            type="primary",
                            use_container_width=True,
                        )
                        if submitted_su:
                            su_res = auth_store.register_user(
                                username=su_user,
                                password=su_pw,
                                role=su_role,
                                display_name=su_display,
                            )
                            if su_res.ok and su_res.user is not None:
                                st.success("Account created. Entering workspace...")
                                st.session_state["auth_user"] = su_res.user
                                st.rerun()
                            else:
                                st.error(su_res.error or "Could not create account.")
                st.caption(
                    "Local single-workstation access control using PBKDF2-HMAC-SHA256 "
                    "salted hashes and failed-attempt lockout in SQLite."
                )
        return

    @st.cache_resource(show_spinner=False)
    def _cached_predictor(exp_name: str, dev: str) -> TorchMobileNetV3Predictor:
        return _load_predictor(exp_name, dev)

    # Read current sensor status once so the header pill stays accurate
    serial_port_val = st.session_state.get("hal_serial_port", "")
    active_telemetry: Optional[TelemetryReadResult] = None
    if adapter.state == HardwareState.SIMULATED:
        active_telemetry = read_environmental_telemetry(HardwareState.SIMULATED, seed=42)
    elif adapter.state == HardwareState.PHYSICAL:
        active_telemetry = read_environmental_telemetry(
            HardwareState.PHYSICAL, serial_port=serial_port_val
        )

    sensor_dot_color = {
        HardwareState.DISCONNECTED: "#657A6E",
        HardwareState.SIMULATED: "#A3E635",
        HardwareState.PHYSICAL: "#39D6B0",
    }.get(adapter.state, "#657A6E")
    sensor_pill_html = (
        f'<span class="fl-pill">'
        f'<span class="oc-status-dot" style="background:{sensor_dot_color};"></span>'
        f'Sensor: {adapter.state.value}</span>'
    )

    nav_pages = [
        "Research Overview",
        "Identify a Leaf",
        "Compare Experiments",
        "Research Session History",
        "Environmental Monitoring",
    ]

    with st.sidebar:
        st.markdown(
            f'<div class="oc-brand-row" style="margin-bottom:0.9rem;">'
            f'{_AUTH_BRAND_SVG}'
            f'<div>'
            f'<div class="oc-brand-name" style="font-size:1.15rem;">FieldLeaf</div>'
            f'<div class="oc-brand-tag">Obsidian Canopy</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="oc-sb-label" style="margin-bottom:0.3rem;">Navigation</div>', unsafe_allow_html=True)
        active_page = st.radio(
            "Workspace Navigation",
            options=nav_pages,
            index=0,
            label_visibility="collapsed",
            key="oc_sidebar_nav",
        )
        st.divider()
        st.markdown(
            f'<div class="oc-sb-card">'
            f'<div class="oc-sb-label">Active Account</div>'
            f'<div class="oc-sb-value">{auth_user.display_name}</div>'
            f'<div class="oc-sb-role">{auth_user.role}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="oc-sb-card">'
            f'<div class="oc-sb-label">Hardware Status</div>'
            f'<div class="oc-sb-value" style="margin-top:0.22rem;">'
            f'<span class="oc-status-dot" style="background:{sensor_dot_color};"></span>'
            f'{adapter.state.value}</div>'
            f'<div class="fl-muted" style="font-size:0.74rem;">source: {adapter.source_label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", use_container_width=True, key="sidebar_signout"):
            st.session_state["auth_user"] = None
            st.rerun()

    hero_html = (
        f'<div class="fl-hero">'
        f'<div>'
        f'<h1 class="fl-hero-title">{active_page}</h1>'
        f'<p class="fl-hero-sub">'
        f'5-Class Species Classification Only &middot; Spinacia oleracea L. &middot; No disease/edibility claims'
        f'</p>'
        f'</div>'
        f'<div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">'
        f'{sensor_pill_html}'
        f'<span class="fl-pill">{auth_user.display_name} ({auth_user.role})</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    can_save_log = has_permission(auth_user.role, "save_log")
    can_edit_gt = has_permission(auth_user.role, "edit_ground_truth")
    can_export_csv = has_permission(auth_user.role, "export_csv")

    pil_image: Optional[Image.Image] = st.session_state.get("last_uploaded_pil")

    # ------------------------------------------------------------------
    # PAGE 1: Research Overview
    # ------------------------------------------------------------------
    if active_page == "Research Overview":
        facts = get_fyp_overview_facts()
        ov_html = (
            f'<div class="fl-card">'
            f'<div class="fl-step-label">Research Question</div>'
            f'<div style="font-size:1.08rem;font-weight:600;color:#F0F5F1;line-height:1.5;">{facts["rq"]}</div>'
            f'<div class="fl-muted" style="margin-top:0.55rem;">{facts["scope"]}</div>'
            f'<div class="fl-muted">{facts["species_note"]}</div>'
            f'<div class="fl-muted">{facts["hardware_note"]}</div>'
            f'</div>'
        )
        st.markdown(ov_html, unsafe_allow_html=True)

        om1, om2, om3, om4 = st.columns(4)
        om1.metric("Species Classes", "5")
        om2.metric("Raw Images", "1,344")
        om3.metric("Seed=42 Test Acc", "98.51%")
        om4.metric("Multi-Seed", "Pending")
        st.caption(f"{facts['baseline_caveat']} · {facts['multi_seed_status']}")

        thumbs = get_dataset_sample_thumbnails(max_per_class=1)
        if thumbs:
            st.markdown('<div class="fl-step-label" style="margin-top:0.9rem;">Dataset Samples (1 real image per class)</div>', unsafe_allow_html=True)
            t_cols = st.columns(len(thumbs))
            for col, item in zip(t_cols, thumbs):
                with col:
                    try:
                        with Image.open(item["path"]) as tim:
                            st.image(tim, caption=item["class"], use_container_width=True)
                    except OSError:
                        st.caption(f"{item['class']} (preview unavailable)")

    # ------------------------------------------------------------------
    # PAGE 2: Identify a Leaf
    # ------------------------------------------------------------------
    if active_page == "Identify a Leaf":
        left_col, right_col = st.columns([1.0, 1.15], gap="large")

        with left_col:
            st.markdown('<div class="fl-step-label">Step 1 · Add a Leaf Image</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Upload a photo (JPG, JPEG, or PNG)",
                type=["jpg", "jpeg", "png"],
                key="identify_uploader",
            )
            camera_img = None
            if hasattr(st, "camera_input"):
                with st.expander("Use camera instead (optional)", expanded=False):
                    camera_img = st.camera_input("Take a leaf photo", key="identify_camera")

            active_file = camera_img if camera_img is not None else uploaded
            pil_image: Optional[Image.Image] = None
            if active_file is not None:
                val_img = validate_and_load_uploaded_image(active_file)
                if val_img.ok and val_img.image is not None:
                    pil_image = val_img.image
                    st.session_state["last_uploaded_pil"] = pil_image
                    st.image(pil_image, caption="Selected leaf photo", use_container_width=True)
                else:
                    st.error(f"Invalid image upload: {val_img.error}")

            sample_id = st.text_input(
                "Sample ID (optional)",
                value="",
                placeholder="e.g., PLOT-A-012",
                key="identify_sample_id",
            )
            lux_enabled = st.checkbox("Add a manual light reading (lux)", value=False)
            manual_lux: Optional[float] = (
                st.number_input("Light reading (lux)", min_value=0.0, value=0.0, step=10.0)
                if lux_enabled
                else None
            )

            st.divider()
            st.markdown('<div class="fl-step-label">Step 2 · Choose Model & Device</div>', unsafe_allow_html=True)
            experiment = st.selectbox(
                "Model",
                options=[config.EXP_A_NAME, config.EXP_B_NAME],
                format_func=lambda key: _FRIENDLY_EXPERIMENT_LABELS.get(key, key),
                key="identify_model",
            )
            device = st.selectbox(
                "Device",
                options=get_device_options(),
                index=0,
                format_func=lambda d: "CPU (recommended)" if d == "cpu" else d.upper(),
                key="identify_device",
            )

            meta = inspect_model_artifacts(experiment)
            warning_msg = get_config_warning_banner(meta)
            if warning_msg:
                st.warning("This model's configuration file is still pending export. Running with default settings.")
                st.caption(warning_msg)
            else:
                st.caption(f"Model configuration ready · `config_status={meta.config_status}`")

            run_btn = st.button(
                "Identify Leaf Species",
                type="primary",
                disabled=pil_image is None,
                use_container_width=True,
            )

        with right_col:
            st.markdown('<div class="fl-step-label">Step 3 · Identification Result</div>', unsafe_allow_html=True)
            if run_btn and pil_image is not None:
                with st.spinner("Running MobileNetV3-Small on workstation..."):
                    predictor = _cached_predictor(experiment, device)
                    result = predictor.predict_pil(pil_image)
                st.session_state["last_result"] = {
                    "result": result,
                    "sample_id": sample_id,
                    "manual_lux": manual_lux,
                    "device": device,
                    "hardware_state": adapter.state,
                    "telemetry": active_telemetry,
                }

            last = st.session_state["last_result"]
            if last is not None:
                result = last["result"]
                shown_label = (
                    ABSTENTION_LABEL
                    if getattr(result, "is_ood", False)
                    else result.predicted_class
                )
                label_color = "#FCD34D" if getattr(result, "is_ood", False) else "#A3E635"
                st.markdown(
                    f'<div class="fl-card">'
                    f'<div class="fl-muted">Top-1 Predicted Species</div>'
                    f'<div style="font-size:1.7rem;font-weight:700;color:{label_color};margin:0.1rem 0;">'
                    f'{shown_label}'
                    f'</div>'
                    f'<div class="fl-muted">'
                    f'Species classification only · does not indicate leaf health, disease, or edibility.'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if getattr(result, "is_ood", False):
                    st.warning(getattr(result, "abstention_message", "") or ABSTENTION_MESSAGE)

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{result.confidence * 100.0:.1f}%")
                m2.metric("Speed", f"{result.inference_time_ms:.0f} ms")
                m3.metric("Sensor", last["hardware_state"].value)

                if result.low_confidence_warning:
                    st.warning(
                        f"Low confidence (below {DEFAULT_LOW_CONFIDENCE_THRESHOLD * 100:.0f}%). "
                        "Please double-check this leaf manually before relying on the result."
                    )
                st.caption(
                    f"Technical details: `model={result.model_version}` · "
                    f"`config_status={result.config_status}` · "
                    f"`threshold_note={CONFIDENCE_THRESHOLD_NOTE}`",
                    help="The low-confidence cutoff is a preliminary heuristic until calibrated on a held-out validation set.",
                )

                prob_rows = sorted(
                    get_probability_rows(result),
                    key=lambda r: r["probability_pct"],
                    reverse=False,
                )
                if px is not None:
                    fig = px.bar(
                        prob_rows,
                        x="probability_pct",
                        y="class",
                        orientation="h",
                        text="probability_pct",
                        labels={"class": "", "probability_pct": "Probability (%)"},
                        range_x=[0, 100],
                        color_discrete_sequence=["#A3E635"],
                        title="Confidence Across All 5 Species",
                    )
                    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont_color="#F0F5F1")
                    fig.update_layout(
                        template="plotly_dark",
                        height=290,
                        margin=dict(l=10, r=36, t=40, b=20),
                        plot_bgcolor="rgba(16, 29, 24, 0.7)",
                        paper_bgcolor="rgba(0, 0, 0, 0)",
                        font=dict(color="#F0F5F1"),
                        xaxis=dict(gridcolor="#263B30", color="#9AAFA3"),
                        yaxis=dict(color="#F0F5F1"),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.table(get_probability_rows(result))

                st.divider()
                st.markdown("**Researcher-Confirmed Ground Truth (Optional & Manual)**")
                st.caption(
                    "Leave blank if unverified. This field is never auto-filled from the model prediction."
                )
                gt_selection = st.selectbox(
                    "Verified species",
                    options=list(GROUND_TRUTH_OPTIONS),
                    index=0,
                    format_func=lambda v: "Leave blank (unverified)" if v == "" else v,
                    key="identify_gt_select",
                )
                save_notes = st.text_input(
                    "Notes (optional)",
                    value="",
                    placeholder="Field conditions, leaf orientation, lighting notes...",
                    key="identify_notes",
                )
                if not can_save_log:
                    st.caption("Viewer role is read-only. Sign in as a **researcher** to save records to the session log.")
                if st.button(
                    "Save to Session Log",
                    type="primary",
                    use_container_width=True,
                    disabled=not can_save_log,
                ):
                    row = build_history_row(
                        result=result,
                        sample_id=last["sample_id"],
                        manual_lux=last["manual_lux"],
                        device=last["device"],
                        researcher_ground_truth=gt_selection,
                        hardware_state=last["hardware_state"],
                    )
                    st.session_state["history"].append(row)
                    telem: Optional[TelemetryReadResult] = last.get("telemetry")
                    reading = telem.reading if (telem is not None and telem.ok) else None
                    rec_id = store.save_record(
                        {
                            "timestamp_utc": row["timestamp_utc"],
                            "sample_id": row["sample_id"],
                            "sensor_source_label": get_source_label(last["hardware_state"]),
                            "device_id": reading["device_id"] if reading else "",
                            "temperature_c": reading["temperature_c"] if reading else None,
                            "humidity_percent": reading["humidity_percent"] if reading else None,
                            "light_lux": (
                                reading["light_lux"] if reading else last["manual_lux"]
                            ),
                            "model_version": row["model_version"],
                            "config_status": row["config_status"],
                            "predicted_class": row["predicted_class"],
                            "confidence": row["confidence"],
                            "inference_time_ms": row["inference_time_ms"],
                            "low_confidence_warning": row["low_confidence_warning"],
                            "notes": save_notes,
                            "confirmed_ground_truth": gt_selection,
                        }
                    )
                    st.success(f"Saved to session log (record `{rec_id[:8]}`). View it in the 'Session Log & CSV' tab.")
            else:
                st.markdown(
                    """
                    <div class="fl-card">
                      <div style="font-size:1.05rem;font-weight:600;color:#F0F5F1;">Ready when you are</div>
                      <p class="fl-muted">
                        Upload or capture a leaf photo on the left, choose Model A or Model B, and click
                        <strong>Identify Leaf Species</strong> to see probabilities for all 5 winter leafy vegetables.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # PAGE 3: Compare Experiments
    # ------------------------------------------------------------------
    if active_page == "Compare Experiments":
        st.markdown('<div class="fl-step-label">Side-by-Side Comparison</div>', unsafe_allow_html=True)
        st.write("Run **Model A** (standard augmentation) and **Model B** (illumination & background augmentation) on the exact same leaf photo.")

        cmp_upload = st.file_uploader(
            "Upload a photo to compare (or leave empty to reuse your Step 1 photo)",
            type=["jpg", "jpeg", "png"],
            key="compare_uploader",
        )
        cmp_pil: Optional[Image.Image] = None
        if cmp_upload is not None:
            cmp_val = validate_and_load_uploaded_image(cmp_upload)
            if cmp_val.ok and cmp_val.image is not None:
                cmp_pil = cmp_val.image
            else:
                st.error(f"Invalid comparison image: {cmp_val.error}")
        elif pil_image is not None:
            cmp_pil = pil_image

        cmp_device = st.selectbox(
            "Device for comparison",
            options=get_device_options(),
            index=0,
            format_func=lambda d: "CPU (recommended)" if d == "cpu" else d.upper(),
            key="compare_device",
        )

        cmp_btn = st.button(
            "Compare Model A vs Model B",
            type="primary",
            disabled=cmp_pil is None,
        )
        if cmp_pil is None:
            st.info("Upload a leaf photo here (or in the 'Identify Leaf' tab) to run a comparison.")

        if cmp_btn and cmp_pil is not None:
            with st.spinner("Running both models on your image..."):
                pred_a = _cached_predictor(config.EXP_A_NAME, cmp_device)
                pred_b = _cached_predictor(config.EXP_B_NAME, cmp_device)
                st.session_state["last_comparison"] = compare_models_on_pil(
                    cmp_pil,
                    exp_a_predictor=pred_a,
                    exp_b_predictor=pred_b,
                    device=cmp_device,
                )

        last_cmp = st.session_state.get("last_comparison")
        if last_cmp is not None:
            if last_cmp.top1_agreement:
                st.markdown('<span class="fl-badge-agree">✓ Models Agree</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="fl-badge-disagree">! Models Disagree</span>', unsafe_allow_html=True)

            st.write("")
            ca, cb, cd = st.columns([1.2, 1.2, 0.9])
            with ca:
                st.markdown(
                    f"""
                    <div class="fl-card">
                      <div class="fl-step-label">Model A · Standard Aug</div>
                      <div style="font-size:1.45rem;font-weight:700;color:#A3E635;">{last_cmp.exp_a.predicted_class}</div>
                      <div class="fl-muted">Confidence: <strong>{last_cmp.exp_a.confidence * 100.0:.2f}%</strong> · {last_cmp.exp_a.inference_time_ms:.0f} ms</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with cb:
                st.markdown(
                    f"""
                    <div class="fl-card">
                      <div class="fl-step-label">Model B · Illum & BG Aug</div>
                      <div style="font-size:1.45rem;font-weight:700;color:#39D6B0;">{last_cmp.exp_b.predicted_class}</div>
                      <div class="fl-muted">Confidence: <strong>{last_cmp.exp_b.confidence * 100.0:.2f}%</strong> · {last_cmp.exp_b.inference_time_ms:.0f} ms</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with cd:
                st.metric(
                    "Confidence Delta (B − A)",
                    f"{last_cmp.confidence_delta_b_minus_a * 100.0:+.2f} pts",
                )

            for w in last_cmp.warnings:
                st.warning(w)

            delta_rows = format_comparison_delta_rows(last_cmp)
            if px is not None:
                chart_rows: List[Dict[str, Any]] = []
                for r in delta_rows:
                    chart_rows.append({"Species": r["class"], "Model": "Model A", "Probability (%)": r["exp_a_pct"]})
                    chart_rows.append({"Species": r["class"], "Model": "Model B", "Probability (%)": r["exp_b_pct"]})
                fig_cmp = px.bar(
                    chart_rows,
                    x="Species",
                    y="Probability (%)",
                    color="Model",
                    barmode="group",
                    range_y=[0, 100],
                    color_discrete_map={"Model A": "#A3E635", "Model B": "#39D6B0"},
                    title="5-Class Probability Comparison (Model A vs Model B)",
                )
                fig_cmp.update_layout(
                    template="plotly_dark",
                    height=330,
                    margin=dict(l=10, r=20, t=42, b=20),
                    plot_bgcolor="rgba(16, 29, 24, 0.7)",
                    paper_bgcolor="rgba(0, 0, 0, 0)",
                    font=dict(color="#F0F5F1"),
                    xaxis=dict(color="#F0F5F1"),
                    yaxis=dict(gridcolor="#263B30", color="#9AAFA3"),
                )
                st.plotly_chart(fig_cmp, use_container_width=True)
            else:
                st.table(delta_rows)

            st.caption(
                f"Technical status: Model A `config_status={last_cmp.exp_a_config_status}` · "
                f"Model B `config_status={last_cmp.exp_b_config_status}`"
            )

        with st.expander("About Seed=42 Baseline", expanded=False):
            st.write(
                "Neither Model A nor Model B is declared an automatic winner here. "
                "Single-split validation reached a `val_macro_f1=1.0000` ceiling, so multi-seed "
                "and external field testing are still needed before drawing generalization claims."
            )
            st.caption(get_seed42_reference_note())
            cal_data = load_calibration_summary()
            if cal_data is not None:
                st.markdown("**Read-Only Calibration & Bootstrap Reference (seed=42)**")
                cal_rows: List[Dict[str, Any]] = []
                for exp_key in (config.EXP_A_NAME, config.EXP_B_NAME):
                    entry = cal_data.get(exp_key)
                    if not isinstance(entry, dict):
                        continue
                    ci = entry.get("test_acc_bootstrap_95ci", [])
                    ci_str = (
                        f"[{ci[0]:.4f}, {ci[1]:.4f}]"
                        if isinstance(ci, list) and len(ci) == 2
                        else "n/a"
                    )
                    cal_rows.append(
                        {
                            "Experiment": exp_key,
                            "Val Temp (T)": entry.get("val_temperature_T"),
                            "Test Raw ECE": entry.get("test_raw_ece"),
                            "Test Cal ECE": entry.get("test_cal_ece"),
                            "Test Acc 95% CI": ci_str,
                            "Test Errors": len(entry.get("test_errors", [])),
                        }
                    )
                if cal_rows:
                    st.table(cal_rows)
                st.caption(
                    "Displayed read-only from `outputs/experiments_seed42/calibration_and_bootstrap_seed42.json`. "
                    "Runtime prediction confidence and heuristic threshold remain unchanged."
                )
            else:
                st.caption("No `calibration_and_bootstrap_seed42.json` artifact found.")

    # ------------------------------------------------------------------
    # PAGE 4: Research Session History
    # ------------------------------------------------------------------
    if active_page == "Research Session History":
        st.markdown('<div class="fl-step-label">Saved Research Records</div>', unsafe_allow_html=True)
        persisted_rows = store.list_records(limit=200)

        top_l, top_r = st.columns([2, 1])
        with top_l:
            st.caption(f"Local SQLite log: `{DEFAULT_SQLITE_PATH}` ({len(persisted_rows)} record(s) shown)")
        with top_r:
            if st.button(
                "Export & Prepare CSV",
                disabled=(not persisted_rows) or (not can_export_csv),
                use_container_width=True,
            ):
                out_csv = store.export_csv(DEFAULT_CSV_PATH)
                st.success(f"Exported to `{out_csv.name}`.")

        if persisted_rows:
            st.dataframe(persisted_rows, use_container_width=True, hide_index=True)

            if DEFAULT_CSV_PATH.is_file() and can_export_csv:
                st.download_button(
                    label="Download CSV Log",
                    data=DEFAULT_CSV_PATH.read_text(encoding="utf-8"),
                    file_name=DEFAULT_CSV_PATH.name,
                    mime="text/csv",
                )
            elif not can_export_csv:
                st.caption("CSV export and ground-truth edits require the **researcher** or **admin** role.")

            st.divider()
            st.markdown("**Update Researcher-Confirmed Ground Truth**")
            st.caption(
                "Use this form after manually verifying a leaf specimen. "
                "Leaving the species blank clears the ground truth back to unverified."
            )
            rec_ids = [r["record_id"] for r in persisted_rows]
            with st.form("gt_update_form", clear_on_submit=False):
                target_id = st.selectbox(
                    "Select saved record",
                    options=rec_ids,
                    format_func=lambda rid: f"{rid[:8]}…",
                    disabled=not can_edit_gt,
                )
                updated_gt = st.selectbox(
                    "Confirmed species",
                    options=list(GROUND_TRUTH_OPTIONS),
                    index=0,
                    format_func=lambda v: "Leave blank (unverified)" if v == "" else v,
                    disabled=not can_edit_gt,
                )
                updated_notes = st.text_input("Notes (optional)", value="", disabled=not can_edit_gt)
                submitted_gt = st.form_submit_button("Save Ground Truth Update", disabled=not can_edit_gt)
                if submitted_gt and can_edit_gt:
                    store.update_ground_truth(
                        target_id,
                        confirmed_ground_truth=updated_gt,
                        notes=updated_notes,
                    )
                    st.success(f"Updated ground truth for record `{target_id[:8]}`.")
                    st.rerun()
        else:
            st.info("No records saved yet. Identify a leaf in Tab 1 and click 'Save to Session Log'.")

    # ------------------------------------------------------------------
    # PAGE 5: Environmental Monitoring
    # ------------------------------------------------------------------
    if active_page == "Environmental Monitoring":
        g_col, s_col = st.columns([1.15, 1.0], gap="large")

        with g_col:
            st.markdown('<div class="fl-step-label">How to Use FieldLeaf</div>', unsafe_allow_html=True)
            st.markdown(
                """
                <div class="fl-card">
                  <p><strong>1. Identify Leaf</strong> — Upload or capture a photo, pick Model A or Model B, and view top-1 species probabilities across all 5 classes. Optionally record a researcher-confirmed label and save to your local log.</p>
                  <p><strong>2. Compare Exp A vs B</strong> — Run both models on one image side-by-side to inspect agreement, confidence delta (B − A), and per-class probability shifts.</p>
                  <p><strong>3. Session Log & CSV</strong> — Review saved SQLite records, update verified ground-truth labels later, and export everything as a clean CSV file for analysis.</p>
                  <p><strong>4. Sensors & Guide</strong> — Switch between Disconnected, Simulated, or Physical ESP32 sensor modes to attach ambient temperature, humidity, and light readings to saved logs.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "Scope note: Species classification only (no disease, health grading, or edibility claims). "
                "Image inference runs locally on this computer's CPU/CUDA — the ESP32 microcontroller does NOT run MobileNetV3-Small."
            )

        with s_col:
            st.markdown('<div class="fl-step-label">Environmental Sensor Mode</div>', unsafe_allow_html=True)
            hal_options = [s.value for s in HardwareState]
            selected_hal = st.selectbox(
                "Sensor source",
                options=hal_options,
                index=hal_options.index(adapter.state.value),
                key="hal_mode_select",
            )
            if HardwareState(selected_hal) != adapter.state:
                adapter.set_state(HardwareState(selected_hal))
                st.rerun()

            st.caption(f"{get_hardware_badge_text(adapter.state)} · source=`{adapter.source_label}`")

            if adapter.state == HardwareState.PHYSICAL:
                st.text_input(
                    "ESP32 Serial Port",
                    value=serial_port_val,
                    placeholder="e.g., COM3",
                    key="hal_serial_port",
                )

            if adapter.state == HardwareState.SIMULATED:
                sim_res = read_environmental_telemetry(HardwareState.SIMULATED, seed=42)
                if sim_res.ok and sim_res.reading is not None:
                    r = sim_res.reading
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Temperature", f"{r['temperature_c']:.1f} °C")
                    c2.metric("Humidity", f"{r['humidity_percent']:.1f}%")
                    c3.metric("Light", f"{r['light_lux']:.0f} lux")
                    st.caption(f"Deterministic simulated feed · device=`{r['device_id']}` · source=`{sim_res.source_label}`")
            elif adapter.state == HardwareState.PHYSICAL:
                phys_res = read_environmental_telemetry(
                    HardwareState.PHYSICAL,
                    serial_port=st.session_state.get("hal_serial_port", ""),
                )
                if phys_res.ok and phys_res.reading is not None:
                    r = phys_res.reading
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Temperature", f"{r['temperature_c']:.1f} °C")
                    c2.metric("Humidity", f"{r['humidity_percent']:.1f}%")
                    c3.metric("Light", f"{r['light_lux']:.0f} lux")
                    st.caption(f"Live ESP32 feed · device=`{r['device_id']}` · source=`{phys_res.source_label}`")
                else:
                    st.warning(f"Physical sensor unavailable: {phys_res.error}")
            else:
                st.info("No sensor connected. Predictions and manual lux entries still work normally.")


if __name__ == "__main__":
    run_dashboard()
