# FieldLeaf — Live Demo Script & Viva Checklist

## 1. Pre-Demo Preparation

1. Confirm `.venv` is ready and launch the dashboard:
   ```powershell
   H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m streamlit run H:\FieldLeaf_FYP\src\app\dashboard.py
   ```
2. Keep 2–3 held-out leaf images ready from `Dataset\Extracted_RAW\` (e.g., `Spinach`, `Radish Leaves`, `Purslane`).
3. Verify the top header displays:
   - `FieldLeaf`
   - `5-Class Species Classification Only | Spinacia oleracea L. | No disease/edibility claims`
   - Live sensor status pill (`Disconnected`, `Simulated`, or `Physical`).

## 2. Step-by-Step Live Demo Script (4 Tabs)

1. **Tab 1 — `Identify Leaf`**
   - Upload a leaf photo (note: only `.jpg`, `.jpeg`, `.png` accepted; invalid/corrupt files are rejected cleanly).
   - Optionally enter a `Sample ID` (e.g., `DEMO-01`) and manual lux reading.
   - Choose `Model A` or `Model B` and `CPU (recommended)`.
   - Click **Identify Leaf Species** — explain the top-1 species, confidence %, latency (ms), and horizontal 5-class probability bar chart.
   - Point out that the low-confidence cutoff (`60%`) is a preliminary heuristic, **not** a calibrated medical/agronomic guarantee.
   - Show the **Researcher-Confirmed Ground Truth** selector defaulting to `Leave blank (unverified)` — emphasize that it is **never auto-populated from the model prediction**.
   - Click **Save to Session Log**.
2. **Tab 2 — `Compare Exp A vs B`**
   - Reuse the Step 1 photo (or upload a fresh one) and click **Compare Model A vs Model B**.
   - Walk through the Agreement/Disagreement badge, side-by-side confidence/latency cards, `Confidence Delta (B − A)`, and grouped 5-class bar chart.
   - Open **About Seed=42 Baseline** and explicitly highlight:
     - Single-split `val_macro_f1=1.0000` ceiling caveat.
     - Read-only calibration summary (`val_temperature_T`, `raw ECE`, `cal ECE`, bootstrap 95% CI, test errors).
     - No automatic winner claim; `multi_seed_summary.json` is still pending.
3. **Tab 3 — `Session Log & CSV`**
   - Show the persisted SQLite record with `sensor_source_label` (`disconnected`, `simulated`, or `physical`) and `confirmed_ground_truth` blank/`NULL` until manually verified.
   - Demonstrate updating ground truth via the manual form (and clearing it back to blank if needed).
   - Click **Export & Prepare CSV** → **Download CSV Log** (note formula-injection sanitization on text fields).
4. **Tab 4 — `Sensors & Guide`**
   - Switch between `Disconnected` and `Simulated` to show deterministic ambient telemetry (`temperature_c`, `humidity_percent`, `light_lux`) and header pill update.
   - Explain that `Physical` gracefully reports unavailable if no ESP32 / `pyserial` is attached.
   - Reiterate explicitly: **ESP32 does NOT run MobileNetV3-Small**; firmware is unbuilt/untested bench prep.

## 3. Manual Browser UI Verification Checklist

- [ ] Botanical light theme renders cleanly (forest-green `#143D29` header bar, `#F7F9F7` background, white rounded cards).
- [ ] Tab 1 upload, inference, Plotly horizontal bar chart, blank ground-truth selector, and SQLite save work end-to-end.
- [ ] Tab 2 side-by-side comparison cards, grouped bar chart, and read-only calibration expander render without errors.
- [ ] Tab 3 SQLite table refreshes after saving/updating ground truth, and CSV download opens cleanly in Excel/Calc.
- [ ] Tab 4 sensor mode switch updates both metric cards and top header status pill.
- [ ] Invalid file upload (e.g., `.txt` renamed to `.jpg`) displays a clean error without crashing.

## 4. Expected Examiner Questions & Honest Caveats

- **Why is `val_macro_f1=1.0000` not proof of generalization?** Because a single seed=42 split saturated the validation ceiling; multi-seed and external field evaluation remain necessary (`multi_seed_summary.json` is not yet generated).
- **Are the synthetic stress tests external field data?** No—they are derived from held-out test copies.
- **Why does the dashboard keep `confirmed_ground_truth` blank?** To prevent circular/confirmation bias where model predictions masquerade as verified botanical labels.
- **Is the ESP32 running deep learning?** No. It is draft bench-prep firmware for BH1750 + DHT11/22 ambient telemetry over USB-Serial NDJSON; inference runs on the laptop CPU/CUDA.
- **How are uploads, paths, and exports hardened?** Extension/size/pixel-bomb/PIL verification on uploads, `relative_to()` containment on paths, `weights_only=True` checkpoint loading, parameterized SQLite queries, optional env-only HMAC hook (`FIELDLEAF_SENSOR_HMAC_SECRET`), and CSV formula-injection neutralization.
