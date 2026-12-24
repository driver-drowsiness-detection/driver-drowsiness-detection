# MARVEL Complete Branch Guide, Teammate Setup & Interview Handbook

**Branch:** `arushi/complete-4-layers` (branched from `cnn-generalization` commit `9ef6236`)  
**Prepared:** 24 December 2026  
**Status:** Full 4-layer laptop prototype implemented and verified (`287/287` automated tests passed; `6/6` real local LLM strict benchmark passed; real Windows SAPI voice output verified). Physical Jetson Nano + NoIR camera testing and blinded multi-participant evaluation remain the next hardware/study milestones.

---

## Table of Contents

1. [What This Branch Completes (Executive Summary)](#1-what-this-branch-completes-executive-summary)
2. [Complete 4-Layer Architecture & Visual Diagrams](#2-complete-4-layer-architecture--visual-diagrams)
3. [Deep Dive Into What Changed on `arushi/complete-4-layers`](#3-deep-dive-into-what-changed-on-arushicomplete-4-layers)
4. [Teammate Setup & Reproduction Guide (From Clone to Hearing LLM Sound)](#4-teammate-setup--reproduction-guide-from-clone-to-hearing-llm-sound)
5. [Engineering Trade-Offs: Why We Picked This, Why Not That](#5-engineering-trade-offs-why-we-picked-this-why-not-that)
6. [Interview Preparation: 15 Typical Questions & Strong Answers](#6-interview-preparation-15-typical-questions--strong-answers)
7. [Honest Verification Boundary & Next Milestones](#7-honest-verification-boundary--next-milestones)

---

## 1. What This Branch Completes (Executive Summary)

The MARVEL project follows a **four-layer automotive driver monitoring architecture**:

| Layer | Responsibility | Status on `cnn-generalization` (`9ef6236`) | Status on `arushi/complete-4-layers` |
| --- | --- | --- | --- |
| **1. Perception** | Capture camera/video frames, detect face landmarks, extract eye/mouth/pose geometry & crops, apply quality & freshness gates | Completed on laptop | Completed + opt-in LAB-luminance **CLAHE** (`--clahe`) for low-light experiments |
| **2. Cognition** | Run **EAR**, **RGB CNN**, and **Weighted Fusion** in parallel through independent elapsed-time controllers & rolling windows | Core done; missing fatigue tier state machine, mouth duration tracker, and personal EAR baseline calibration | **Completed on laptop:** added hysteresis **`FatigueState`** operational tiers, supporting **`MouthTracker`** (MAR duration), and **guided personal open-eye EAR calibration** (`scripts/calibrate_personal_ear.py`) |
| **3. Reasoning** | Turn confirmed monitoring events into short, safe, context-aware spoken alerts using an offline local LLM | **Partially completed:** `SmolLM2-360M-Instruct` failed wording validation 100% of the time and always fell back; HuggingFace-only; closure-only without rich telemetry | **Completed & verified on laptop:** tuned 1-shot structured prompting achieves **6/6 (100% pass rate, 2.18 s median CPU)**; rich telemetry context (`closure_s`, `episode_count`, `tier`, `closure_fraction`, `yawn_count`, `mar`); supports `MONITORING_UNAVAILABLE`; added **`local_chat`** (`llama.cpp`/Ollama HTTP) for Jetson Nano & **`mock`** backend |
| **4. Actuation** | Fire an immediate fixed tone/buzzer independently of LLM, then synthesize & speak the warning clearly | Windows-only tone + SAPI; speech blocked on Linux; no tone/speech preemption; no GPIO buzzer interface | **Completed on laptop & Jetson-ready:** cross-platform TTS (**Windows SAPI**, **Piper**, **eSpeak-NG**), cross-platform playback (`winsound` + Linux `aplay`), **450 ms tone lead-time & active speech preemption**, opt-in **Jetson GPIO buzzer** adapter |
| **Observability** | Live HUD overlay, reproducible JSONL logs, automated HTML reports | Eye states, timing, and event scoring only | Extended live HUD + profiler + standalone **HTML report** to display **LLM reasoning latency/pass rates/spoken sentences** and **operational closure-burden tiers** |

### Verified Measurements on This Branch

| Verification Check | Measured Result | Scope / Limit |
| --- | --- | --- |
| Full automated test suite (`pytest` with real MediaPipe `.task` model) | **287 passed, 0 failed** (2 skipped optional tests) | Software & component integration on Windows laptop |
| Real `SmolLM2-360M-Instruct` CPU benchmark (`--strict-allowlist`, 6 scenarios) | **6 / 6 accepted (100% pass rate, 0 fallbacks)**, **2.18 s median** (`1.56 s` – `2.50 s`), model load `7.88 s` | Synthetic telemetry events on laptop CPU; Jetson Nano latency still pending |
| End-to-end 4-layer offline check (`check_marvel.py --check-voice` on frozen `phase1.c08667da`) | Real MediaPipe (`no_face` on blank), real **`rgb_v1.onnx`** (`sha256=c08667da...`, `ramp_logit=5.34667349` exact match), real `SmolLM2` (`local_llm`), real Windows SAPI WAV (`3.17 s` audio), 3-mode temporal events (`4.5 s` alert, `6.0 s` recovery, `9.0 s` unavailable), HTML report saved | Component & pipeline check; physical speaker audibility requires a listener |
| Prior RGB webcam & endurance baseline (preserved untouched on `phase1.c08667da`) | 114 reviewed pairs: Fusion `12/16`, EAR `11/16`, RGB CNN `10/16`, Old IR CNN `0/16`, `0/98` false closures; 10-min paced replay (`17,390` frames): `28.86 ms` p95 processing, `0` decision mismatches | Single calibration participant; independent multi-participant study still needed |

---

## 2. Complete 4-Layer Architecture & Visual Diagrams

### 2.1 End-to-End System Architecture

![Complete 4-Layer MARVEL Architecture](assets/01_four_layer_architecture.png)

Every frame flows strictly **left to right** through immutable data contracts (`Frame` → `Eye` → `Estimate` → `Decision` → `Event`):

```mermaid
flowchart LR
    A["Camera / Video / Replay<br/>(LiveCapture 1-slot queue)"] --> B["Opt-in LAB CLAHE<br/>(--clahe)"]
    B --> C["MediaPipe FaceLandmarker<br/>Single Face + ROI + Quality Gates"]
    C --> D1["EAR Branch<br/>6-pt Geometry"]
    C --> D2["RGB CNN Branch<br/>OpenCV ONNX DNN"]
    C --> D3["Supporting Signals<br/>MAR + 6-pt HeadPose"]
    D1 --> E["Weighted Fusion<br/>0.75*p_EAR + 0.25*p_CNN"]
    D2 --> E
    D1 --> F["3 Independent Timers<br/>Trigger + ClosureWindow + FatigueState"]
    D2 --> F
    E --> F
    D3 --> G["Telemetry Enricher<br/>(no raw frames)"]
    F --> H["IMMEDIATE PATH<br/>900 Hz Tone + Opt-in GPIO Buzzer"]
    F --> G
    G --> I["ASYNC REASONING PATH<br/>VoiceWorker: SmolLM2 / llama.cpp / mock"]
    I --> J["Strict Safety Filter<br/>checked_wording() or Fallback"]
    J --> K["Cross-Platform TTS + Speaker<br/>Win SAPI / Piper / eSpeak-NG<br/>(450ms lead-time + preemption)"]
    F --> L["Live HUD + JSONL Log + Auto HTML Report"]
```

### 2.2 Real-Time Concurrency & Audio Preemption Timeline

A core safety principle of MARVEL is that **slow AI reasoning can never block the camera or delay the first warning**. The timeline below shows how the four concurrent components interact during a confirmed eye-closure episode:

![Asynchronous LLM and Immediate Alert Timeline](assets/02_llm_actuation_timeline.png)

```mermaid
sequenceDiagram
    participant Cam as Camera Worker Process
    participant Main as Main Vision + Cognition Loop
    participant Tone as FixedAlert / GPIO Thread
    participant LLM as VoiceWorker (Child Process)
    participant TTS as VoiceOutput (TTS Thread)

    Cam->>Main: Frame (1-slot latest queue, monotonic t)
    Note over Main: Eyes closed continuously for 1.50 s
    Main->>Tone: submit(PROLONGED_CLOSURE) -> Immediate 900 Hz Beep
    Main->>TTS: delay_for_tone(0.45 s) & stop any old speech
    Main->>LLM: submit(enriched telemetry JSON)
    Note over Main: Vision loop keeps running at ~28 FPS unblocked!
    LLM-->>Main: generated (~2.1 s): "Please pull over when safe and take a break."
    Note over Main: Is episode_id still active? YES -> forward to TTS
    Main->>TTS: submit(validated sentence)
    TTS-->>Main: playback_requested (Windows SAPI / Piper / eSpeak-NG)
    Note over Main: Driver opens eyes for 0.50 s -> RECOVERED
    Main->>TTS: poll(active_episode=None) -> stop playback immediately
```

### 2.3 Measured Local LLM Benchmark (`SmolLM2-360M-Instruct` on CPU)

On `cnn-generalization` (`9ef6236`), the freeform prompt produced `"Warning: Prolonged eye closure detected by the monitoring system."`, which failed safety validation **100% of the time** because it gave no actionable safe-stop instruction. An early prompt draft caused the 360M model to echo the prompt on 2 of 3 cases. Our final 1-shot structured prompt in [`prompt_builder.py`](../src/marvel/reasoning/prompt_builder.py) achieved **6 / 6 (100%) strict pass rate** with **2.18 s median** CPU latency — inside the proposal's 1–3 s target even without a GPU:

![SmolLM2-360M-Instruct Benchmark Results](assets/03_llm_benchmark_results.png)

| Scenario Tested | Measured Context Sent to LLM | Generated Warning (`source: local_llm`) | CPU Latency |
| --- | --- | --- | ---: |
| `first_closure_1_5s` | `closure=1.50s, alerts=1` | *"Please pull over when safe and take a break."* | **1.70 s** |
| `extended_closure_3_0s` | `closure=3.00s, alerts=1, tier=HIGH_CLOSURE_BURDEN, recent_closure=42%` | *"Prolonged eye closure detected; please pull over when safe and rest."* | **2.11 s** |
| `repeated_closure_2nd` | `closure=1.80s, alerts=2, recent_closure=28%` | *"Repeated eye closures detected; please pull over at the next safe place and rest."* | **2.25 s** |
| `repeated_closure_3rd_severe` | `closure=4.00s, alerts=3, recent_closure=55%` | *"Repeated eye closures detected; please pull over at the next safe place and rest."* | **2.25 s** |
| `closure_with_mouth_opening` | `closure=2.00s, alerts=1, mouth_openings=2` | *"Prolonged eye closure and frequent mouth opening detected; please pull over when safe and rest."* | **2.50 s** |
| `monitoring_unavailable` | `kind=MONITORING_UNAVAILABLE` | *"Driver monitoring is unavailable; please check the camera when safely stopped."* | **1.56 s** |

### 2.4 Operational Fatigue Tiers & 3-Mode Webcam Evidence

![Operational Closure-Burden Tiers and 3-Mode Comparison](assets/04_fatigue_state_and_fusion_flow.png)

For reference, here is the existing recorded webcam replay timeline from the `phase1.c08667da` RGB baseline (all three methods running on identical timestamps):

![Recorded RGB Camera Replay Timeline](assets/rgb_camera_timeline.svg)

And the camera calibration diagnostic comparing EAR vs RGB CNN distributions on reviewed webcam crops:

![Camera Calibration Diagnostic](assets/camera_calibration_diagnostic_2026_11_10.png)

---

## 3. Deep Dive Into What Changed on `arushi/complete-4-layers`

All 25 files added or updated in commit `abed5bb` (zero changes to `configs/phase1.json` or `configs/phase1-comparison.json`):

| Area | File | What It Does |
| --- | --- | --- |
| **Reasoning** | [`src/marvel/reasoning/prompt_builder.py`](../src/marvel/reasoning/prompt_builder.py) | Validates telemetry allowlist, maps telemetry to 5 operational scenarios, builds compact 1-shot prompts for small models, enforces adversarial safety checks (`checked_wording`) and scenario-specific fallbacks. |
| **Reasoning** | [`src/marvel/reasoning/local_model.py`](../src/marvel/reasoning/local_model.py) | Exports `LocalGenerator` (pinned offline `SmolLM2-360M-Instruct`), `LocalChatGenerator` (local-only HTTP client for `llama.cpp`/Ollama with SSRF/redirect/credential/size guards), `MockGenerator`, and `create_generator()`. |
| **Reasoning** | [`src/marvel/reasoning/worker.py`](../src/marvel/reasoning/worker.py) | Isolated `spawn` multiprocessing worker supporting `local_hf`, `local_chat`, and `mock`, plus both `PROLONGED_CLOSURE` and `MONITORING_UNAVAILABLE`, with hard 8 s generation timeout, 90 s startup timeout, and stale-episode discarding. |
| **Reasoning** | [`scripts/benchmark_warning_text.py`](../scripts/benchmark_warning_text.py) | Reproducible 6-scenario benchmark script outputting pass rate, median/max latency, and exact raw LLM responses. |
| **Cognition** | [`src/marvel/cognition/state_machine.py`](../src/marvel/cognition/state_machine.py) | `FatigueState` hysteresis state machine (`LOW_CLOSURE_BURDEN` / `ELEVATED_CLOSURE_BURDEN` / `HIGH_CLOSURE_BURDEN` / `PROLONGED_CLOSURE` / `INSUFFICIENT_WINDOW` / `UNKNOWN`). Disabled (`UNDECIDED`) by default unless `--fatigue-tiers` or `--fatigue-policy` is passed. |
| **Cognition** | [`src/marvel/cognition/mouth.py`](../src/marvel/cognition/mouth.py) | `MouthTracker` tracks sustained high-MAR episodes (`>= 0.60` for `>= 1.2 s`) over a rolling 120 s window as supporting context only (`is_yawn_diagnosis: False`). |
| **Cognition** | [`src/marvel/cognition/pipeline.py`](../src/marvel/cognition/pipeline.py), [`comparison.py`](../src/marvel/cognition/comparison.py), [`camera_pipeline.py`](../src/marvel/cognition/camera_pipeline.py) | Integrates `FatigueState`, `MouthTracker`, per-mode `episode_counts`, and `enrich_event_for_voice()` without breaking existing 3-mode comparison contracts. |
| **Cognition** | [`scripts/calibrate_personal_ear.py`](../scripts/calibrate_personal_ear.py) | Guided personal open-eye EAR baseline calibrator (trims lowest 15% blink frames, validates IQR stability, computes relative cutoff `0.72 * median_open_ear`, outputs JSON compatible with `load_fit()` and `--ear-fit`). |
| **Perception** | [`src/marvel/perception/preprocess.py`](../src/marvel/perception/preprocess.py) | Opt-in LAB-space luminance CLAHE (`apply_clahe_bgr`) that boosts low-light contrast without altering color channels or mutating the source image. |
| **Actuation** | [`src/marvel/actuation/speech.py`](../src/marvel/actuation/speech.py) | Cross-platform offline TTS: `windows_sapi` (Windows), `piper` (Linux/Jetson neural TTS), `espeak` (`espeak-ng` fallback), with auto-selection and safe stdin data passing. |
| **Actuation** | [`src/marvel/actuation/voice.py`](../src/marvel/actuation/voice.py), [`speech_alerts.py`](../src/marvel/actuation/speech_alerts.py) | Cross-platform async WAV playback (`winsound` / `aplay`), `delay_for_tone(0.45)` lead-time window, immediate speech preemption on new alert or recovery, and pluggable LLM backend wiring. |
| **Actuation** | [`src/marvel/actuation/buzzer.py`](../src/marvel/actuation/buzzer.py) | Opt-in non-blocking Jetson GPIO buzzer (`GpioBuzzer`) requiring an explicit BOARD pin number, plus `--gpio-dry-run` for laptop testing. |
| **Runtime & UI** | [`src/marvel/runtime.py`](../src/marvel/runtime.py), [`scripts/monitor.py`](../scripts/monitor.py), [`src/marvel/observability/overlay.py`](../src/marvel/observability/overlay.py) | CLI flags for `--fatigue-tiers`, `--clahe`, `--profile`, `--voice-backend`, `--voice-endpoint`, `--voice-model-name`, `--speak-unavailable`, `--gpio-pin`, `--gpio-dry-run`, plus updated live HUD showing tier, rolling closure fraction, mouth count, and latest voice status. |
| **Reporting** | [`scripts/profile_runtime.py`](../scripts/profile_runtime.py), [`scripts/session_report.py`](../scripts/session_report.py), [`scripts/check_marvel.py`](../scripts/check_marvel.py), [`scripts/jetson_check.py`](../scripts/jetson_check.py) | Summarizes and renders **Reasoning & Voice Actuation** and **Operational Closure-Burden Tiers** in the JSON summary and HTML report; adds `--check-voice` and `--profile` verification support. |
| **Tests & Docs** | [`tests/test_completed_layers.py`](../tests/test_completed_layers.py), [`docs/CONTINUATION_SUMMARY.md`](CONTINUATION_SUMMARY.md), [`.gitignore`](../.gitignore) | 12 comprehensive unit/integration tests covering adversarial LLM safety, real local HTTP `local_chat`, mock worker process, hysteresis tiers, mouth tracker, personal calibration round-trip, CLAHE, Linux TTS, tone preemption, GPIO buzzer, and HTML report rendering. |

---

## 4. Teammate Setup & Reproduction Guide (From Clone to Hearing LLM Sound)

Follow these exact steps on a Windows 10/11 laptop (x64, Python 3.11 installed, working webcam and unmuted speakers).

### Step 1: Fetch and Switch to This Branch

**Option A — Fresh clone (recommended if starting clean):**

```powershell
git clone --branch arushi/complete-4-layers --single-branch https://github.com/driver-drowsiness-detection/driver-drowsiness-detection.git
Set-Location driver-drowsiness-detection
```

**Option B — You already have the repo cloned locally:**

```powershell
Set-Location C:\path\to\driver-drowsiness-detection
git status --short   # Make sure you save or commit any local work first
git fetch origin
git switch --track origin/arushi/complete-4-layers
git pull --ff-only origin arushi/complete-4-layers
git rev-parse --short HEAD
```

### Step 2: Create the Python 3.11 Environment (With LLM + Vision Support)

> **Why `.venv-cognition` instead of only `.venv-perception`?**  
> `setup_marvel.cmd` creates `.venv-perception`, which intentionally skips PyTorch and `transformers` so standard CV runs stay lightweight. To run the local `SmolLM2-360M-Instruct` LLM on your laptop, install the full cognition/LLM packages into `.venv-cognition` (note that `run_marvel.cmd` automatically prefers `.venv-cognition` whenever it exists!).

```powershell
# 1. Verify Python 3.11 is available
py -3.11 -V

# 2. Create .venv-cognition
py -3.11 -m venv .venv-cognition
$py = '.\.venv-cognition\Scripts\python.exe'

# 3. Install perception + runtime + ONNX + PyTorch (CPU) + HuggingFace Transformers
& $py -m pip install --upgrade pip
& $py -m pip install -r environments\windows-runtime.txt
& $py -m pip install torch onnx transformers huggingface-hub safetensors
& $py -m pip check
```

*(If your laptop has an NVIDIA CUDA GPU and you want GPU-accelerated LLM/training, install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) instead of the plain `torch` line above. CPU already runs SmolLM2 in ~2.18 s.)*

### Step 3: Download the Public Pinned Models (MediaPipe + SmolLM2-360M)

Both scripts verify exact SHA256 checksums automatically and never overwrite existing verified files:

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'

# 1. Download MediaPipe FaceLandmarker v1 (~3.7 MB) -> models/face_landmarker.task
& $py scripts\download_landmarker.py

# 2. Download pinned SmolLM2-360M-Instruct (~724 MB, Apache-2.0) -> models/llm/SmolLM2-360M-Instruct/
& $py scripts\download_voice_model.py
```

### Step 4: Verify the Frozen RGB CNN Weights (`phase1.c08667da`)

On branch `arushi/complete-4-layers`, `models/exports/rgb_v1.onnx` and `models/exports/rgb_v1.onnx.json` are **already included in the checkout** (commit `e1d8d30`), matching `configs/phase1.json` (`phase1.c08667da`) directly! Verify they exist:

```powershell
Get-ChildItem models\exports\rgb_v1.onnx*
```

Keep `configs/phase1.json` and `configs/phase1-comparison.json` unchanged.  
*(Note: If you later switch to `cnn-generalization` where binary weights are excluded, copy those two files from `MARVEL-Desktop.zip` or run with `--ear-only`.)*

### Step 5: Verify Automated Tests & Real LLM Benchmark

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'

# 1. Run full automated test suite (expect ~287 passed, 0 failed)
$env:MARVEL_TEST_MODEL = (Resolve-Path 'models\face_landmarker.task').Path
& $py -m pytest -q

# 2. Benchmark real SmolLM2-360M-Instruct across all 6 scenarios (expect 6/6, 100% pass, ~2.2s median)
& $py scripts\benchmark_warning_text.py --strict-allowlist
```

### Step 6: Hear the Final LLM + Spoken Sound Output (No Webcam Needed — 12 Seconds)

Turn your laptop speaker volume up (make sure it is **not muted**), then run this single command to verify **fixed 900 Hz alert tone + real SmolLM2-360M generation + Windows SAPI spoken audio**:

```powershell
.\.venv-cognition\Scripts\python.exe -c "import sys, tempfile, winsound; from pathlib import Path; sys.path.insert(0, 'src'); from marvel.actuation.audio import windows_tone; from marvel.reasoning.local_model import LocalGenerator; from marvel.actuation.speech import render_speech; gen = LocalGenerator('models/llm/SmolLM2-360M-Instruct'); r = gen.generate({'kind':'PROLONGED_CLOSURE','event_id':'test:1','episode_id':'ep:1','closure_s':2.0,'episode_count':1}); print('LLM:', r['source'], '|', r['text'], '|', round(r['generation_s'], 2), 's'); p = Path(tempfile.gettempdir()) / 'marvel_voice_test.wav'; p.unlink(missing_ok=True); render_speech(r['text'], p); print('Playing beep + spoken LLM warning...'); windows_tone(); winsound.PlaySound(str(p), winsound.SND_FILENAME)"
```

**What you should see and hear:**
1. Console prints: `LLM: local_llm | Please pull over when safe and take a break. | ~2.0 s`
2. Your speakers play a short **900 Hz beep**, immediately followed by a clear spoken voice saying **"Please pull over when safe and take a break."**

### Step 7: Run the Full Offline 4-Layer System Check + Open HTML Report

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'

# With rgb_v1.onnx present (uses frozen profile phase1.c08667da):
& $py scripts\check_marvel.py --check-voice --open

# Without rgb_v1.onnx yet (skips ONNX probe, still tests MediaPipe + timers + SmolLM2 + Windows SAPI):
& $py scripts\check_marvel.py --ear-only --check-voice --open
```

### Step 8: Run the Live Webcam Application & Hear Real-Time Beep + LLM Voice!

**With RGB CNN weights (`rgb_v1.onnx`) installed — all 3 modes (EAR + RGB CNN + Fusion) + operational tiers + local SmolLM2 LLM voice + auto HTML report:**

```powershell
.\run_marvel.cmd --fatigue-tiers --voice llm --report --open-report
```

**Without `rgb_v1.onnx` (EAR-only + operational tiers + local SmolLM2 LLM voice + auto HTML report):**

```powershell
.\run_marvel.cmd --ear-only --fatigue-tiers --voice llm --report --open-report
```

**Optional — Personal 20-second open-eye EAR calibration before running live:**

```powershell
& $py scripts\calibrate_personal_ear.py --seconds 20 --output reports\local\my_ear_fit.json
.\run_marvel.cmd --ear-fit reports\local\my_ear_fit.json --fatigue-tiers --voice llm --report --open-report
```

**Live demo tips so you hear the LLM voice reliably:**
1. Sit facing the webcam in even lighting. Look normally at the screen for **10–12 seconds** right after startup so the background `VoiceWorker` process finishes loading `SmolLM2-360M-Instruct`. *(If you trigger an alarm during the first few seconds before the LLM is ready, MARVEL intentionally plays the instant fixed fallback voice instead of delaying the alert.)*
2. Test a **normal quick blink** (~0.2 s) → confirm **no alarm** fires.
3. Now **close both eyes steadily for ~4 seconds**:
   - At **1.5 s**, you hear the **immediate 900 Hz beep** and the HUD turns red (`ALARM`).
   - Keep eyes closed ~2–3 s longer while `SmolLM2-360M` generates and Windows SAPI speaks the contextual warning out loud.
   - *(Safety behavior by design: if you reopen your eyes for 0.5 s before the LLM finishes generating, MARVEL marks `RECOVERED` and cancels the stale voice alert so it does not nag you after you have already woken up.)*
4. Press **`Q`** or **`Esc`** to quit. The standalone **HTML report** opens in your browser — scroll to **Reasoning & voice actuation** and **Operational closure-burden tiers** to inspect exact latencies, LLM pass/fallback counts, spoken sentences, and the eye-state timeline SVG.

### Step 9: Later Export to Jetson Nano (When Hardware Is Ready)

Follow [JETSON_SWITCH.md](JETSON_SWITCH.md). Because the vision runtime uses **OpenCV ONNX** (no PyTorch needed at runtime) and the reasoning layer supports **`local_chat`** (`llama-server` / Ollama) + Linux TTS (**Piper** / **eSpeak-NG**) + ALSA (`aplay`) + opt-in **GPIO buzzer**, moving to the Jetson Nano requires **zero code rewrites** — only CLI flags:

```bash
# Example Jetson Nano command using local llama.cpp server (4-bit GGUF) or paired laptop IP:
python3 scripts/monitor.py \
  --config configs/local-nano.yaml \
  --fatigue-tiers \
  --voice llm --voice-backend local_chat \
  --voice-endpoint http://127.0.0.1:8080/v1/chat/completions \
  --voice-model-name smollm2-360m-q4 \
  --gpio-pin 12
```

---

## 5. Engineering Trade-Offs: Why We Picked This, Why Not That

Review this table carefully before any viva, project demo, or technical interview.

| # | Decision | What We Picked | What We Rejected (Why Not That?) | Honest Trade-Off / Limit |
| -: | --- | --- | --- | --- |
| 1 | **Face & Landmark Detector** | **MediaPipe Tasks `FaceLandmarker`** (478 landmarks, `num_faces=2`) | **dlib 68-pt HOG/CNN** (slower on CPU, brittle under head rotation, fewer eyelid landmarks) or **Haar Cascades** (high false positives, no eyelid points) | MediaPipe wheel compatibility on original JetPack 4.6 / Python 3.6 Jetson Nano is an open board gate (`JETSON_SWITCH.md`). |
| 2 | **Eye Crop Geometry** | **Corner-width-based box (`1.6 × w` wide, `0.8 × w` tall)** centered on eye corners `P0, P3` | **Bounding box of the 6 eyelid points** (when eyes close, vertical height collapses near 0 px → unusable sliver right when the CNN needs to detect closure!) | Axis-aligned crop; does not rotate-normalize extreme head roll. |
| 3 | **Detection Architecture** | **Parallel Geometric EAR + Compact RGB CNN + Weighted Calibrated Fusion** feeding shared temporal controllers | **Pure EAR rules** (fails when landmarks jitter or glasses/eye shapes vary) or **End-to-End CNN-LSTM** (needs massive independently labelled video sequences and is harder to debug/audit on edge hardware) | Requires calibrating EAR into probability space before fusing; superiority must be proved on unseen users. |
| 4 | **CNN Training Data & Normalization** | **RGBEyeCNN** trained on **CEW + RT-BENE** with **per-crop channel standardization** (`min_std=12`) and a **2×4 spatial grid** | **Grayscale IR MRL CNN** (`0–1` brightness scaling + `AdaptiveAvgPool2d(1)`) — failed completely on RGB webcams (`0 / 16` closed recall, AUC `0.229`) due to IR→RGB domain shift and global pooling losing eyelid-vs-eyebrow position | Public CEW/RT-BENE labels are weak pair/face labels and exclude glasses; retraining/recalibration will still be needed for actual NoIR Jetson footage. |
| 5 | **Fusion Strategy** | **Linear weighted average of calibrated scores** `0.75 * p_EAR + 0.25 * p_CNN` (both branches must be valid) | **Averaging raw EAR with CNN probability** (mathematically invalid — raw EAR `0.18` is not a probability, and decreases when closure increases) or **silent single-branch fallback** (hides abstentions and distorts fair comparison) | Requiring both branches to be valid lowers coverage slightly if one branch fails; we report coverage explicitly alongside recall. |
| 6 | **Default Alert Source** | Keep **EAR** as default audible source while logging all 3 modes simultaneously | **Switching default to Fusion immediately** based on `12/16` vs `11/16` on a single calibration participant (statistically weak — a 1-pair difference on calibration data cannot justify changing the production default) | Needs a blinded multi-participant study (`review_events.py`) before promoting Fusion or `75%` CNN weight. |
| 7 | **Temporal Decision Logic** | **Elapsed-time state machine (`Trigger` + `ClosureWindow` + `FatigueState`)** on monotonic/media clocks | **Frame-count thresholds** (e.g., "closed for 45 frames" — breaks completely whenever FPS drops from 30 FPS to 15 FPS, turning a 1.5 s threshold into 3.0 s!) | Strict `max_gap_s = 0.25 s` interrupts confirmation if inference stalls; conservative by design. |
| 8 | **Missing / Disagreeing Eyes** | **Conservative bilateral agreement** (`OPEN`+`OPEN`=`OPEN`, `CLOSED`+`CLOSED`=`CLOSED`, everything else=`UNKNOWN`); never impute `0` | **Imputing `EAR=0` on missing face** (looks like closed eyes → false alarms) or **treating `UNKNOWN` as `OPEN`** (silently clears an active alarm if the driver's head drops out of frame!) | Sacrifices some coverage during winks or partial occlusion; we report coverage openly. |
| 9 | **Two-Path Actuation** | **Deterministic immediate 900 Hz beep / GPIO buzzer** in parallel with **asynchronous LLM + TTS** | **Serial `CV → LLM → Speaker` pipeline** (as drawn in early proposals — a 2–8 s LLM stall or crash would delay or silence the safety alert!) | Fixed beep is less informative than speech, so both paths complement each other with a 450 ms lead window. |
| 10 | **LLM Model & Prompting** | **Offline `SmolLM2-360M-Instruct`** + **1-shot structured prompt** + **strict adversarial `checked_wording()` validator** + context fallback | **Cloud APIs** (violates on-device privacy, fails offline in tunnels/highways, adds network latency) or **7B+ local models** (exceeds 4 GB Jetson Nano RAM) or **unconstrained freeform 360M generation** (produced non-actionable or prompt-echoing text) | Constrained safety wording trades open-ended linguistic creativity for 100% predictable, medically honest, non-harmful driver instructions. |
| 11 | **Concurrency Model** | **Dedicated `multiprocessing` (`spawn`) processes** for `LiveCapture` and `VoiceWorker` + `ThreadPoolExecutor(1)` for audio/TTS | **Single-threaded loop** (camera read or LLM blocks UI/vision) or **Python threads for PyTorch LLM** (GIL contention + cannot forcibly terminate a hung inference call on hard timeout!) | Process spawn adds ~8 s one-time startup and IPC image copy overhead, which is bounded by 1-slot queues. |
| 12 | **Laptop vs Jetson LLM Runtime** | **Pluggable backends:** `local_hf` (PyTorch/Transformers on laptop) + **`local_chat`** (`llama.cpp` / Ollama HTTP for Jetson Nano 4-bit GGUF or paired laptop) | **Running FP32 HuggingFace PyTorch on Jetson Nano 4 GB** (~1.5 GB RAM for weights+runtime alone, causing OOM alongside CV + OS!) | Requires launching `llama-server` separately on Nano or paired companion laptop and benchmarking memory with `tegrastats`. |
| 13 | **Personal EAR Calibration** | **Guided 20 s open-eye baseline** (`calibrate_personal_ear.py`) frozen for the session, trimming lowest 15% blink frames | **Continuous online auto-adaptation** (dangerous: if a driver slowly droops their eyelids over 10 minutes, a continuously adapting baseline normalizes drowsiness away!) | Requires the user to look naturally with eyes open for ~15–20 s once per session/lighting change. |
| 14 | **Low-Light Enhancement** | **Opt-in LAB-luminance CLAHE (`--clahe`)** disabled by default | **Always-on RGB histogram equalization** (distorts color balance expected by `RGBEyeCNN` and amplifies sensor noise in normal daylight) | CLAHE enhances contrast of existing signal; it cannot replace physical IR illumination in pitch darkness. |

---

## 6. Interview Preparation: 15 Typical Questions & Strong Answers

### Architecture & System Design

**Q1. Give me a 60-second elevator pitch of MARVEL.**
> "MARVEL is a real-time, privacy-preserving driver drowsiness monitoring prototype organized into four decoupled layers: Perception, Cognition, Reasoning, and Actuation. We capture timestamped frames, extract facial landmarks and width-normalized eye crops with MediaPipe, and run three independent eye-closure detectors on the exact same frames — geometric EAR, a trained RGB CNN exported to ONNX, and calibrated weighted fusion — each feeding its own elapsed-time state machine. When sustained closure crosses 1.5 seconds, a deterministic warning tone fires immediately without waiting on AI text generation, while an isolated background process runs a local 360M-parameter LLM (`SmolLM2-360M-Instruct`) with strict safety guardrails to deliver a context-aware spoken alert via offline TTS. Everything runs locally on a laptop today with zero cloud calls, and the architecture uses OpenCV ONNX and a local `llama.cpp` HTTP adapter so it ports cleanly to a 4 GB Jetson Nano."

**Q2. Why did you split the system into 4 layers with immutable data contracts (`Frame`, `Eye`, `Estimate`)?**
> "Because hardware, models, and runtimes change independently — for example, moving from Windows DirectShow + SAPI + PyTorch to Jetson CSI/GStreamer + Piper/eSpeak + `llama.cpp` + OpenCV ONNX. By enforcing immutable contracts carrying `sample_id`, monotonic timestamp `t`, continuity `track`, and anatomical `side`, we can swap a camera driver, CNN backend, or LLM engine without touching temporal logic, and we prevent subtle bugs like fusing a left eye from frame 42 with a right eye from frame 41."

**Q3. Why is the immediate warning completely decoupled from the LLM?**
> "In a safety system, latency and failure modes of a generative model must never gate the primary alarm. Even a 360M model takes ~2 seconds on CPU and could time out or produce an unsuitable sentence. So we use a two-path actuation architecture: at `t = 1.5 s`, the fixed 900 Hz tone (and optional GPIO buzzer) fires immediately, while the LLM runs asynchronously in a separate child process with an 8-second hard timeout, strict output validation, a 450 ms audio lead window, and automatic stale-alert cancellation if the driver reopens their eyes."

---

### Computer Vision & Machine Learning

**Q4. Why did your first CNN (trained on MRL) fail on your laptop webcam, and how did you diagnose and fix it?**
> "Our first CNN trained on the MRL Eye dataset achieved 93.5% validation accuracy on MRL, dropped to 72.5% on unseen MRL test subjects, and got **0 out of 16** closed eye pairs on real laptop webcam footage (ROC AUC `0.229`). Through a controlled diagnostic, we found three root causes: (1) domain shift from infrared MRL imagery to visible-light RGB webcams, (2) naive `0–1` grayscale scaling that made the network hyper-sensitive to exposure (`55/228` decisions flipped under 30% simulated darkening), and (3) `AdaptiveAvgPool2d(1)` destroying spatial layout needed to tell eyelids from eyebrows. We retrained a compact `RGBEyeCNN` on public RGB datasets (CEW + RT-BENE) with strict subject-grouped splits, per-crop channel standardization (`min_std=12`), and a `2×4` spatial feature grid before the linear head. On the exact same webcam crops, ROC AUC jumped from `0.229` to `0.924`, closed detections went from `0/16` to `10/16` with `0/98` false closures, and darkening flips dropped from `55` to `2`."

**Q5. How do you crop eyes so that closed eyes don't disappear?**
> "If you crop using the min/max `y` coordinates of the upper and lower eyelid landmarks, a closed eye collapses to almost zero height — starving the CNN right when it matters most. Instead, we derive both crop width (`1.6 × eye_width`) and crop height (`0.8 × eye_width`) from the Euclidean distance between the horizontal eye corners (`P0` and `P3`), centered at their midpoint. Closing the eyelid changes vertical separation, not corner width, so open and closed eyes produce identical crop shapes."

**Q6. Why can't you simply average raw EAR and CNN output for fusion?**
> "Raw EAR is a geometric ratio (typically `~0.30` open, `~0.15` closed) that *decreases* when eyes close, whereas the CNN outputs a closure probability in `[0, 1]` that *increases* when eyes close. Averaging them mixes incompatible units and opposite directions. Instead, we fit a monotonicity-constrained decreasing logistic mapping (`slope < 0`) from raw EAR to closure probability on a held-out calibration partition, temperature-scale the CNN logits on the same partition, and only then compute `alpha * p_CNN + (1 - alpha) * p_EAR` on aligned same-frame, same-eye observations."

**Q7. How do you prevent data leakage when training and calibrating your eye models?**
> "Adjacent video frames and left/right eyes from the same person are highly correlated. Random frame-level splits leak identity and lighting across train and test, inflating accuracy artificially. Our manifest validator enforces globally namespaced `subject_id`, `session_id`, and `video_id` group separation across `train`, `calibration`, `validation`, and `test`, plus SHA256 deduplication of resized eye crops and strict cross-script artifact hash verification."

---

### Temporal Logic & Real-Time Systems

**Q8. Why use elapsed monotonic time instead of frame counts, and how do you distinguish a blink from drowsiness?**
> "A frame-count rule like 'closed for 45 frames' silently doubles its duration if FPS drops from 30 to 15 under load. Our `Trigger` controller tracks strictly increasing elapsed timestamps (`time.monotonic()` live, media timestamps in replay): a normal blink lasts ~150–400 ms and resets the closure timer when eyes reopen, while sustained bilateral closure for `1.5 s` (with inter-frame gaps `<= 0.25 s`) emits exactly one `PROLONGED_CLOSURE` event. Clearing the alarm requires `0.5 s` of valid reopening (hysteresis), preventing alarm chatter."

**Q9. What happens when the driver looks away, covers the camera, or a passenger leans into frame?**
> "We treat missing or ambiguous observations explicitly as `UNKNOWN`, never as `OPEN` or `CLOSED`. If two faces are detected (`num_faces=2`) or the face leaves `driver_roi`, perception rejects the frame so we never silently monitor a passenger. Crucially, `UNKNOWN` interrupts a *pending* closure timer (we don't fabricate closure from missing frames) AND **never clears an already active alarm** (if a driver nods off and drops out of frame, the alarm stays active). After `2.0 s` of continuous `UNKNOWN`, the system emits a separate `MONITORING_UNAVAILABLE` notification."

**Q10. Why use `multiprocessing` (`spawn`) instead of Python `threading` for camera capture and LLM inference?**
> "Two reasons: first, Python's GIL and native C++/PyTorch calls can block sibling threads and starve the vision loop. Second, you cannot forcibly kill a hung Python thread — if a native webcam driver stalls or the LLM hangs past its 8-second deadline, `multiprocessing.Process.terminate()` reliably reclaims the worker without freezing the main monitoring loop."

**Q11. Why does your `ClosureWindow` say "closure-fraction proxy" instead of claiming clinical P80 PERCLOS?**
> "True P80 PERCLOS has a strict physical definition: the percentage of time eyelids cover at least 80% of the pupil over a defined window, validated against ground-truth eyelid annotations. Our `ClosureWindow` measures time-weighted binary closed-state fraction over a 60-second window (withholding output until 80% valid observation coverage is reached). Calling it an operational closure-fraction proxy and labelling `FatigueState` tiers as proxies (`LOW/ELEVATED/HIGH_CLOSURE_BURDEN`) is scientifically honest — cameras measure visible eye behavior, not clinical sleep stages."

---

### Local LLM, Safety & Actuation

**Q12. How did you stop a tiny 360M-parameter LLM from hallucinating or giving unsafe driving advice?**
> "We combine three layers of defense: (1) **Strict telemetry allowlist** (`prompt_builder.py`) — the LLM receives only scalar event telemetry (`closure_s`, `episode_count`, `tier`, `closure_fraction`, `mouth_openings`), never raw images or unverified claims; (2) **Compact 1-shot structured prompting** tuned specifically for `SmolLM2-360M-Instruct`, which lifted strict validation pass rate from `0%` to `100%` (6/6) while cutting CPU latency from `4.59 s` to `2.18 s` median; and (3) **Adversarial post-validation (`checked_wording`)** that rejects negations (`"Do not stop"`, `"unsafe"`), multi-sentence hallucinations (`"... Keep driving."`), diagnostic words (`"asleep"`, `"microsleep"`), and prompt echoes, seamlessly substituting a safe fixed fallback whenever any check fails."

**Q13. Why does the LLM sometimes seem silent if you open your eyes right after hearing the beep?**
> "That is intentional stale-alert cancellation, not a bug. Every alert episode gets a unique `episode_id`. If the driver wakes up and keeps their eyes open for `0.5 s` (`RECOVERED`) while the LLM is still generating or TTS is still rendering, `VoiceWorker` and `VoiceOutput` detect that `active_episode` no longer matches and discard or stop the speech (`speech_stale_discarded`) so the cabin isn't flooded with delayed, irrelevant warnings."

---

### Edge Deployment (Jetson Nano) & Evaluation

**Q14. How will this fit on a 4 GB Jetson Nano without running out of memory?**
> "We engineered the runtime specifically for that 4 GB ceiling: (1) the CNN runs via **OpenCV DNN on exported ONNX** (`rgb_v1.onnx`, ~95 KB–300 KB) so PyTorch is **not** needed for vision inference; (2) our peak laptop vision working set during a 10-minute replay was ~155 MiB; (3) for the LLM, instead of loading FP32 HuggingFace PyTorch (~1.5 GB RAM), we built the `local_chat` adapter to call a 4-bit quantized GGUF model via `llama.cpp` (`llama-server`, ~250–350 MB RAM) either on-device or offloaded over localhost/LAN to a paired companion device; and (4) we provide standalone Python 3.6-compatible probes (`jetson_camera_probe.py`, `jetson_check.py`) and cross-platform replay parity (`compare_replays.py`) to benchmark memory, `tegrastats` thermals, and latency before claiming board readiness."

**Q15. What are the biggest current limitations of your prototype, and how would you validate it properly?**
> "Three honest limitations: (1) Our webcam accuracy comparison (`12/16` Fusion, `11/16` EAR, `10/16` RGB CNN) comes from a single calibration participant, so it cannot establish generalization to unseen drivers, glasses, or night lighting. To fix this, we built a blinded continuous-recording review pipeline (`record_camera_session.py` → `review_events.py` with predictions hidden and ordered PNG SHA256 integrity → `evaluate_events.py` & `evaluate_study.py`) that measures 1-to-1 event recall, false alerts per observed negative hour, coverage, and onset-to-alert delay across multiple participants. (2) Physical Jetson Nano, Pi NoIR Camera V2, and speaker/GPIO circuit measurements are still pending hardware access. (3) This is a stationary research prototype, not an automotive-grade certified DMS."

---

## 7. Honest Verification Boundary & Next Milestones

| Milestone | Status | Next Action |
| --- | --- | --- |
| Complete 4-layer laptop software (Perception + Cognition + Reasoning + Actuation + Reports) | **Done & verified** (`287/287` tests, `6/6` LLM strict benchmark, offline 4-layer check) | Keep `arushi/complete-4-layers` (or merge via PR into `cnn-generalization`) |
| RGB baseline weights on `arushi/complete-4-layers` | **Included & verified** (`c08667da`, `ramp_logit=5.34667349`) | Teammates on this branch can run `.\run_marvel.cmd --fatigue-tiers --voice llm --report --open-report` immediately after downloading MediaPipe + SmolLM2 |
| Independent blinded multi-participant study | **Pending data collection** | Record consenting unseen participants (`scripts/record_camera_session.py`), annotate blindly (`scripts/review_events.py`), score (`scripts/evaluate_study.py`) |
| Physical Jetson Nano + Pi NoIR Camera V2 + speaker + GPIO buzzer | **Pending hardware session** | Follow [JETSON_SWITCH.md](JETSON_SWITCH.md), log `tegrastats`, run `jetson_camera_probe.py` & `compare_replays.py`, benchmark `llama-server` GGUF + Piper/eSpeak-NG |
