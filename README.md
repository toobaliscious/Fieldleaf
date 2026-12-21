# Improving Field Robustness of Lightweight Leafy-Vegetable Recognition: An Augmentation Study with Spinach-Class Evaluation

[![Repository](https://img.shields.io/badge/GitHub-toobaliscious%2FFieldleaf-1e4d36?style=flat-square)](https://github.com/toobaliscious/Fieldleaf)
[![Branch](https://img.shields.io/badge/branch-main%20%40%20c210135-2a7b6f?style=flat-square)](https://github.com/toobaliscious/Fieldleaf/tree/main)
[![Tests](https://img.shields.io/badge/unit%20tests-53%20passing-1e4d36?style=flat-square)](#verification-commands)
[![Scope](https://img.shields.io/badge/scope-5--class%20species%20only-4b5d52?style=flat-square)](#fixed-scope--hardware-boundary)

> **Research Question:** Does training-time illumination and background augmentation improve the field-image robustness of a lightweight five-class vegetable classifier, particularly its recognition of ordinary spinach?

FieldLeaf is a local, species-only botanical recognition and environmental-telemetry research platform combining **MobileNetV3-Small** (PyTorch), a **Starlette + React/Vite editorial web studio**, and a preserved **Streamlit fallback dashboard**. Models are evaluated on the 1,344-image curated raw subset of **AgroWinterLeaf-BD** under a leakage-free split (`seed=42`).

---

## Fixed Scope & Hardware Boundary

### Supported Classes (Fixed Alphabetical Order)

| Index | Class Name | Botanical Identity | Notes |
| :---: | --- | --- | --- |
| 0 | `Purslane` | *Portulaca oleracea* | Succulent winter leafy herb |
| 1 | `Radish Leaves` | *Raphanus sativus* | Deeply lobed winter foliage |
| 2 | `Red Amaranth` | *Amaranthus tricolor* | Anthocyanin red-violet lamina |
| 3 | `Spinach` | *Spinacia oleracea* L. | Target evaluation class — **strictly distinct from *Basella alba*** (Malabar spinach) |
| 4 | `Sweet Pumpkin Leaves` | *Cucurbita moschata* | Broad palmate-lobed foliage |

### Strict Exclusions & Compute Boundary

- **Species classification ONLY:** No disease diagnosis, severity scoring, plant health grading, or edibility/safety claims.
- **Laptop-only inference:** MobileNetV3-Small executes locally on the host workstation (CPU default; CUDA only when explicitly available). **The ESP32 microcontroller does NOT run MobileNetV3-Small** — it is strictly an ambient telemetry node (BH1750 lux + DHT11/equivalent temperature & humidity).

---

## Locked Seed=42 Baseline Summary

Authentic read-only benchmark outputs stored in:
- `outputs/experiments_seed42/comparison_exp_a_vs_exp_b.json`
- `outputs/experiments_seed42/calibration_and_bootstrap_seed42.json`

| Experiment | Best Val Macro-F1 | Clean Test Acc | Clean Test Bal Acc | Clean Test Macro-F1 | Spinach F1 | Raw ECE → Cal ECE | Val Temp `T` | Test Acc 95% CI | Test Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `exp_a_ordinary_aug` | `1.0000` | `0.9851` | `0.9836` | `0.9859` | `0.9808` | `0.0806 → 0.0076` | `0.3436` | `[0.9652, 1.0]` | 3 |
| `exp_b_illum_bg_aug` | `1.0000` | `0.9851` | `0.9836` | `0.9859` | `0.9714` | `0.0549 → 0.0102` | `0.4668` | `[0.9652, 1.0]` | 3 |

> **Small-split ceiling caveat & no automatic winner:** Both experiments reached **`val_macro_f1=1.0000`** on the single `seed=42` validation split. This saturation reflects a small-split ceiling rather than proven cross-field generalization. Clean test accuracy (`0.9851`), balanced accuracy (`0.9836`), and macro F1 (`0.9859`) are tied, while Exp A leads slightly on `Spinach` F1 (`0.9808` vs `0.9714`). **Neither experiment (and specifically not Exp B) is declared an automatic overall winner.** Synthetic stress tests in the comparison JSON are derived from held-out test copies, not independent external field photographs.

---

## Honest Artifact & Runtime Caveats

- **Absent artifacts (never fabricated):**
  - `outputs/experiments_seed42/multi_seed_summary.json` — **absent**. Multi-seed runs across independent splits are still required for statistically grounded comparison claims.
  - `Dataset/External_Eval/manifest.json` — **absent**. Independent external in-domain + out-of-distribution (OOD) evaluation has not yet been completed.
- **OOD status:** `FeatureCentroidOODDetector` currently runs in uncalibrated **`energy_confidence_fallback`** mode (runtime abstention threshold `0.60` is heuristic, not externally calibrated).
- **Hardware prep:** `hardware/firmware/esp32_env_telemetry.ino` and `hardware/wiring/pinout_and_safety.md` are **unbuilt / untested bench prep**. `pyserial` is not installed in `.venv`; the host `SerialTelemetryBridge` fails non-fatally to `Disconnected`.
- **Optional sensor auth hook:** `FIELDLEAF_SENSOR_HMAC_SECRET` is disabled when unset in the environment.
- **Calibration JSON:** Displayed read-only for reference; runtime prediction confidence remains unscaled.

---

## Security & Data Hygiene

- **Authentication & lockout:** `SQLiteAuthStore` uses `PBKDF2-HMAC-SHA256` (200,000 iterations, per-user 16-byte random salt, `hmac.compare_digest()`), parameterized SQLite queries, and 5-attempt / 300 s lockout protection.
- **Web sessions & RBAC:** Signed `HttpOnly`, `SameSite=Lax` cookies (`itsdangerous`; set `FIELDLEAF_WEB_SESSION_SECRET` to persist across restarts) with server-side `403` enforcement (`viewer` read/predict/compare/sensors vs. `researcher`/`admin` `save_log`, `edit_ground_truth`, `export_csv`).
- **Input & export hygiene:** 20 MB / 40 MP decompression-bomb guard, EXIF-transpose RGB loading, `resolve_safe_path()` traversal guard, parameterized SQLite persistence, **manual-only `confirmed_ground_truth`** (never auto-populated from predictions), CSV formula-injection neutralization, strict NDJSON validation, and global `X-Content-Type-Options: nosniff`.
- **GitHub exclusions (`https://github.com/toobaliscious/Fieldleaf`, branch `main`, commit `c210135`):** `Dataset/`, `models/**/*.pt` (`.pth`, `.onnx`), `outputs/session_logs/`, `*.db`, `*.sqlite*`, `.env*`, `web/node_modules/`, `web/dist/`, and `.agents/` are excluded from version control.

---

## Quickstart

### Primary Local Demo — Editorial Web Studio (`127.0.0.1:8000`)

Build the React/Vite frontend (required after changes under `web/src/`):

```powershell
npm --prefix H:\FieldLeaf_FYP\web run build
```

Launch the Starlette + Uvicorn server (serves both `/api/*` and the built `web/dist/` SPA):

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m uvicorn src.web.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Routes inside the studio: **Discover**, **Identify**, **External Photo Lab**, **Experiments**, **Research Library**, and **Environment**.

### Fallback UI — Streamlit Research Dashboard

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m streamlit run H:\FieldLeaf_FYP\src\app\dashboard.py
```

### Read-Only External Evaluation Harness

```powershell
H:\FieldLeaf_FYP\.venv\Scripts\python.exe scripts\eval_external.py
```

---

## Architecture & Hosting Reality

| Target | Suitability | Key Realities (RAM, Persistence, Auth & Weights) |
| --- | --- | --- |
| **Local Workstation (`127.0.0.1:8000`)** | **Primary viva / demo** | Full PyTorch CPU/CUDA inference, local SQLite persistence, fast startup, full PBKDF2 auth & RBAC with zero cloud cold starts. |
| **Streamlit Community Cloud** | Fallback UI only | Requires external/excluded checkpoint handling (`models/**/*.pt` are gitignored); local SQLite state is ephemeral across restarts. |
| **Vercel** | Static UI preview only | **Not suitable** for full PyTorch + SQLite inference (serverless size/timeout limits, no persistent local disk); can only host static `web/dist/` pointed at a separate backend. |
| **Google Cloud Run / e2-micro / Render Free** | Limited / caution | 512 MB–1 GB tiers risk OOM with PyTorch + dual checkpoints; container SQLite DBs reset on restart unless backed by persistent storage / managed DB; configure `FIELDLEAF_WEB_SESSION_SECRET` and HTTPS cookie flags before any public exposure. |
| **Hugging Face Spaces (CPU Basic)** | Viable free preview | ~16 GB RAM comfortably hosts PyTorch CPU inference, but local SQLite logs/users remain ephemeral on container rebuild unless persisted externally; supply excluded weights securely at deploy time. |

---

## Directory Map

```text
H:\FieldLeaf_FYP\
├── .streamlit\config.toml            # Botanical light theme for Streamlit fallback
├── Dataset\                          # Preserved raw images & split_manifest_seed42.json (gitignored)
├── docs\demo_and_viva_checklist.md   # Live demo script & viva checklist
├── hardware\
│   ├── firmware\esp32_env_telemetry.ino   # UNBUILT / UNTESTED ESP32 telemetry sketch
│   └── wiring\pinout_and_safety.md        # UNBUILT / UNTESTED wiring & safety notes
├── models\
│   ├── exp_a_ordinary_aug\           # best_model.pt (gitignored) + model_config.json (tracked)
│   └── exp_b_illum_bg_aug\           # best_model.pt (gitignored) + model_config.json (tracked)
├── outputs\
│   ├── experiments_seed42\           # comparison_exp_a_vs_exp_b.json + calibration_and_bootstrap_seed42.json
│   └── session_logs\                 # Runtime SQLite DBs & CSV exports (gitignored)
├── scripts\
│   └── eval_external.py              # External eval + SHA-256 / 8×8 dHash overlap harness
├── src\
│   ├── app\dashboard.py              # Streamlit fallback dashboard
│   ├── auth\                         # SQLiteAuthStore (PBKDF2, lockout, RBAC)
│   ├── hardware\                     # HAL states, simulated sensor, serial bridge
│   ├── inference\                    # Predictor, A/B comparator & OOD detector
│   ├── models\                       # Safe weights_only checkpoint loader
│   ├── security\                     # Upload, path, HMAC hook & CSV sanitization
│   ├── storage\                      # Parameterized SQLiteSessionStore + CSV export
│   └── web\api.py                    # Starlette REST API & static SPA server
├── web\                              # React 19 + TypeScript + Vite editorial botanical studio
└── tests\                            # 53 unit tests covering Phases 2–13
```

---

## Verification Commands

```powershell
# Syntax check
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m py_compile src\app\dashboard.py src\web\api.py

# Full unit test suite (53 tests)
H:\FieldLeaf_FYP\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Frontend production build
npm --prefix H:\FieldLeaf_FYP\web run build
```
