# FieldLeaf — Improving Field Robustness of Lightweight Leafy-Vegetable Recognition

*An Augmentation Study with Spinach-Class Evaluation*

A local, species-only leaf classification and environmental-telemetry research platform built on **MobileNetV3-Small** (PyTorch), a **Starlette + React/Vite editorial web studio**, and a preserved **Streamlit fallback dashboard**, evaluated on the 1,344-image curated raw subset of AgroWinterLeaf-BD.

## Research Question (RQ)

> Does training-time illumination and background augmentation improve the field-image robustness of a lightweight five-class vegetable classifier, particularly its recognition of ordinary spinach (*Spinacia oleracea* L., distinct from *Basella alba*)?

## Fixed Scope & Hardware Caveat

- **Species classification ONLY (5 classes, fixed alphabetical order):**
  1. `Purslane`
  2. `Radish Leaves`
  3. `Red Amaranth`
  4. `Spinach` (*Spinacia oleracea* L., distinct from Malabar spinach *Basella alba*)
  5. `Sweet Pumpkin Leaves`
- **Explicit exclusions:** No disease diagnosis, severity scoring, plant health grading, or edibility/safety claims.
- **Laptop-only inference:** MobileNetV3-Small runs locally on the host workstation (CPU default; CUDA only if explicitly available). **The ESP32 microcontroller does NOT run MobileNetV3-Small**—it is strictly an ambient telemetry node (BH1750 lux + DHT11/equivalent temp & humidity; unbuilt/untested bench prep).

## Seed=42 Summary (Locked Baseline Artifacts)

Source files under `outputs/experiments_seed42/`:
- `comparison_exp_a_vs_exp_b.json` (present, locked read-only)
- `calibration_and_bootstrap_seed42.json` (present, locked read-only)

| Experiment | Best Val Macro-F1 | Clean Test Acc | Clean Test Macro-F1 | Spinach F1 | Raw ECE → Cal ECE | Val Temp `T` | Test Acc 95% CI | Test Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `exp_a_ordinary_aug` | `1.0000` | `0.9851` | `0.9859` | `0.9808` | `0.0806 → 0.0076` | `0.3436` | `[0.9652, 1.0]` | 3 |
| `exp_b_illum_bg_aug` | `1.0000` | `0.9851` | `0.9859` | `0.9714` | `0.0549 → 0.0102` | `0.4668` | `[0.9652, 1.0]` | 3 |

> **Ceiling caveat:** Both runs reached **`val_macro_f1=1.0000`** on the single seed=42 validation split. This saturation does **not** establish cross-field generalization, and neither model is declared an automatic overall winner. Synthetic stress tests in the comparison JSON are derived from held-out test copies, not external field validation.

## Run Commands (`.venv`)

### 1. Primary Web Studio (Starlette API + Built React/Vite UI)

Build the frontend (when `web/src/` changes):

```powershell
npm --prefix H:\FieldLeaf_FYP\web run build
```

Start the local server:

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m uvicorn src.web.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

### 2. Streamlit Fallback Dashboard

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m streamlit run H:\FieldLeaf_FYP\src\app\dashboard.py
```

### 3. Unit Test Suite (53 tests across Phases 2–13)

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 4. External Evaluation Harness (Read-Only)

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe scripts\eval_external.py
```

## Security & Role-Based Access Control (Local Demo Scope)

- **Authentication:** `SQLiteAuthStore` (`PBKDF2-HMAC-SHA256`, 200,000 iterations, per-user 16-byte random salt, `hmac.compare_digest()`, 5-attempt/300s lockout).
- **Web sessions:** Signed `HttpOnly`, `SameSite=Lax` cookies via `itsdangerous` (set `FIELDLEAF_WEB_SESSION_SECRET` in the environment to persist sessions across restarts).
- **Server-side RBAC (`403`):** `viewer` accounts can browse, classify, compare, and view sensors, while `save_log`, `edit_ground_truth`, and `export_csv` require `researcher` or `admin` role.
- **Upload & export hygiene:** 20 MB / 40 MP decompression-bomb guard, EXIF-transpose RGB loading, path traversal protection (`resolve_safe_path`), parameterized SQLite queries, manual-only `confirmed_ground_truth` (never auto-populated), CSV formula-injection neutralization, and global `X-Content-Type-Options: nosniff`.

## Free-Host Deployment Note

Free-tier CPU hosts (such as Render Free, Railway Trial, or Koyeb Starter) are **not ideal for live PyTorch inference** without careful trade-offs:
- **RAM / storage limits:** `torch` + `torchvision` + two `MobileNetV3-Small` checkpoints can approach or exceed 512 MB RAM limits during cold start and model caching.
- **Vercel / serverless hosts:** Vercel is **not suitable** for the full PyTorch + SQLite inference backend (bundle size, execution limits, and lack of persistent local SQLite disk). It could only serve the static `web/dist/` UI against a separately hosted backend.
- **Streamlit Community Cloud:** Requires external or excluded checkpoint handling (since `models/**/*.pt` are gitignored) and faces ephemeral local SQLite state across restarts.
- **Ephemeral disk:** SQLite databases (`fieldleaf_sessions.sqlite3`, `fieldleaf_users.sqlite3`) reset on container restart unless mounted on persistent storage or replaced with a managed database.
- **Large artifacts:** `Dataset/` and `models/**/*.pt` are intentionally excluded from Git via `.gitignore` and would need to be mounted/fetched separately at deploy time.
- **Recommended posture:** Keep FieldLeaf local on the workstation for viva/demos, or use **Hugging Face Spaces (CPU Basic, Docker/Streamlit, 16 GB RAM)** if a free remote preview is required with non-persistent SQLite acknowledged.

## Directory Map

```
H:\FieldLeaf_FYP\
├── .streamlit\config.toml            # Botanical light Streamlit theme
├── Dataset\                          # Preserved raw dataset & split manifest (gitignored)
├── docs\demo_and_viva_checklist.md   # Live demo script & viva checklist
├── hardware\
│   ├── firmware\esp32_env_telemetry.ino   # UNBUILT / UNTESTED ESP32 sketch
│   └── wiring\pinout_and_safety.md        # UNBUILT / UNTESTED wiring & safety notes
├── models\
│   ├── exp_a_ordinary_aug\           # best_model.pt (gitignored) + model_config.json (tracked)
│   └── exp_b_illum_bg_aug\           # best_model.pt (gitignored) + model_config.json (tracked)
├── outputs\
│   ├── experiments_seed42\           # comparison_exp_a_vs_exp_b.json + calibration_and_bootstrap_seed42.json
│   └── session_logs\                 # Local SQLite DBs & CSV exports (gitignored)
├── scripts\
│   └── eval_external.py              # External eval + SHA-256/dHash leakage harness
├── src\
│   ├── app\dashboard.py              # Streamlit fallback dashboard
│   ├── auth\                         # SQLiteAuthStore (PBKDF2 + lockout + RBAC)
│   ├── hardware\                     # HAL, simulated sensor, serial bridge
│   ├── inference\                    # Predictor, A/B comparator & OOD detector
│   ├── models\                       # Safe weights_only checkpoint loader
│   ├── security\                     # Upload, path, HMAC hook & CSV sanitization
│   ├── storage\                      # Parameterized SQLiteSessionStore + CSV export
│   └── web\api.py                    # Starlette REST API & static SPA serving
├── web\                              # React 19 + TypeScript + Vite editorial botanical studio
└── tests\                            # Phases 2–13 unit test suites (53 tests)
```

## Honest Status of Remaining Gaps

- **`multi_seed_summary.json` is absent** (not fabricated). Multi-seed runs across independent splits are still required for statistically grounded comparison claims.
- **`Dataset/External_Eval/manifest.json` is absent** (not fabricated). External in-domain + OOD evaluation has not yet been completed.
- **OOD abstention mode:** `FeatureCentroidOODDetector` currently runs in uncalibrated **`energy_confidence_fallback`** mode (centroids not yet fitted).
- **ESP32 hardware prep is unbuilt and untested:** `hardware\firmware\esp32_env_telemetry.ino` has not been compiled, flashed, or bench-tested; `pyserial` is not installed in `.venv` (host `SerialTelemetryBridge` fails non-fatally to `Disconnected`).
- **Optional HMAC auth hook** (`FIELDLEAF_SENSOR_HMAC_SECRET`) is disabled when no environment secret is configured.
- **Runtime confidence threshold** (`0.60`) remains an uncalibrated heuristic until validation-calibrated thresholds are formally adopted; the calibration JSON is displayed read-only only.
#   F i e l d l e a f  
 