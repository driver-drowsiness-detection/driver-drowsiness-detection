# MARVEL continuation summary (laptop-ready 4-layer system)

Prepared 24 December 2026 on top of `cnn-generalization` (`9ef6236`).

This continuation finishes the remaining software gaps identified in
[HANDOFF.md](HANDOFF.md) and the project proposal across all four layers
(Perception, Cognition, Reasoning, Actuation) while keeping the frozen
baseline profile `configs/phase1.json` (`phase1.c08667da`) untouched.

## What was completed

### 1. Layer 3 — Reasoning (Local LLM + Multi-Backend)

* **Structured telemetry & scenario routing** ([prompt_builder.py](../src/marvel/reasoning/prompt_builder.py)):
  * Accepts validated measured telemetry (`closure_s`, `episode_count`, operational `tier`, rolling `closure_fraction`, supporting `yawn_count` / `mar`, `mode`) while blocking raw frames and file paths.
  * Supports both `PROLONGED_CLOSURE` (escalating across `first_closure`, `extended_closure`, `repeated_closure`, `closure_with_mouth_opening`) and `MONITORING_UNAVAILABLE`.
  * Strict safety validation (`checked_wording`) rejects negations, multi-sentence hallucinations, prompt echoes, diagnostic terms, and unsafe driving claims, falling back cleanly to context-appropriate fixed warnings.
* **Tuned `SmolLM2-360M-Instruct` prompting** ([local_model.py](../src/marvel/reasoning/local_model.py)):
  * Previously rejected 100% of generations on `9ef6236`.
  * Verified on this laptop's CPU (`scripts/benchmark_warning_text.py --strict-allowlist`): **6 / 6 scenarios accepted (100% pass rate, 0 fallbacks)** with **2.18 s median** latency (`1.56 s` – `2.50 s`, within the 1–3 s target).
* **Pluggable backends for laptop and Jetson Nano** ([local_model.py](../src/marvel/reasoning/local_model.py), [worker.py](../src/marvel/reasoning/worker.py)):
  * `local_hf`: Pinned offline HuggingFace `SmolLM2-360M-Instruct` (works on this laptop now).
  * `local_chat`: Local-only OpenAI-compatible HTTP client (`llama.cpp` server / Ollama) for Jetson Nano 4-bit GGUF or paired-laptop offload. Rejects public hosts, credentials in URLs, proxies, redirects, and >32 KB payloads.
  * `mock`: Deterministic instant backend for contract testing without PyTorch.

### 2. Layer 2 — Cognition (Tiers, Mouth Telemetry, Personal Calibration, Low-Light CLAHE)

* **Operational closure-burden state machine** ([state_machine.py](../src/marvel/cognition/state_machine.py)):
  * Implements hysteresis-based rolling burden tiers (`LOW_CLOSURE_BURDEN`, `ELEVATED_CLOSURE_BURDEN`, `HIGH_CLOSURE_BURDEN`, `PROLONGED_CLOSURE`, `INSUFFICIENT_WINDOW`, `UNKNOWN`), opt-in via `--fatigue-tiers` (default `UNDECIDED` preserves baseline behavior).
  * Immediate prolonged-closure alarms always override the rolling window.
* **Supporting MAR prolonged mouth-opening tracker** ([mouth.py](../src/marvel/cognition/mouth.py)):
  * Tracks sustained high-MAR episodes (`PROLONGED_MOUTH_OPENING`, explicitly flagged `is_yawn_diagnosis: False`) without altering the primary eye-closure alarm, feeding recent count into LLM telemetry context.
* **Guided personal open-eye EAR baseline calibration** ([calibrate_personal_ear.py](../scripts/calibrate_personal_ear.py)):
  * Captures a short open-eye webcam session (or offline recording), trims blinks, checks stability (IQR), and writes an `--ear-fit` JSON compatible with `load_fit()`.
* **Opt-in LAB luminance CLAHE** ([preprocess.py](../src/marvel/perception/preprocess.py)):
  * Available via `--clahe` for low-light experiments without altering default baseline parity.

### 3. Layer 4 — Actuation (Cross-Platform TTS, Preemption, Opt-In GPIO Buzzer)

* **Cross-platform offline TTS** ([speech.py](../src/marvel/actuation/speech.py)):
  * Windows: Windows SAPI (`windows_sapi`).
  * Linux / Jetson Nano: `piper` (neural TTS when installed with an `.onnx` voice) and `espeak-ng` (`espeak`).
* **Cross-platform async playback & tone preemption** ([voice.py](../src/marvel/actuation/voice.py), [speech_alerts.py](../src/marvel/actuation/speech_alerts.py)):
  * Uses `winsound` on Windows and `aplay` on Linux/Jetson.
  * Preempts active speech when a new fixed tone fires and holds new speech for a 450 ms lead window so the immediate tone and voice warning do not collide.
* **Opt-in Jetson GPIO buzzer adapter** ([buzzer.py](../src/marvel/actuation/buzzer.py)):
  * Implements the same non-blocking contract as `FixedAlert`, requiring an explicit reviewed BOARD `--gpio-pin` (and supporting `--gpio-dry-run` on a laptop).

### 4. Observability, Reports & Local Runnability

* **Live overlay** ([overlay.py](../src/marvel/observability/overlay.py)) displays operational tier, rolling closure fraction (when ready), recent prolonged mouth openings, and latest voice alert status.
* **Profiler & HTML session report** ([profile_runtime.py](../scripts/profile_runtime.py), [session_report.py](../scripts/session_report.py)) now summarize LLM generation counts/latencies/spoken sentences and operational tier distributions.
* **Flexible `--profile` and `--check-voice` support** ([monitor.py](../scripts/monitor.py), [check_marvel.py](../scripts/check_marvel.py), [jetson_check.py](../scripts/jetson_check.py)):
  * Preserves `configs/phase1.json` (`phase1.c08667da`) as the default baseline once `models/exports/rgb_v1.onnx` is copied from `MARVEL-Desktop.zip`.
  * Supports local laptop testing immediately via `configs/local-mrl-laptop.json` (git-ignored) or `--ear-only`.

## Verified laptop commands

Run from the repository root (`C:\Users\arush\Finalproject\driver-drowsiness-detection`):

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'

# 1. Full automated test suite (287 passed with real MediaPipe landmark model)
$env:MARVEL_TEST_MODEL = (Resolve-Path 'models\face_landmarker.task').Path
& $py -m pytest -q

# 2. Benchmark real SmolLM2-360M-Instruct across all 6 telemetry scenarios
& $py scripts\benchmark_warning_text.py --strict-allowlist

# 3. Full offline 4-layer check (MediaPipe + local ONNX CNN + 3 timers + SmolLM2 + Windows SAPI + HTML report)
& $py scripts\check_marvel.py --profile configs\local-mrl-laptop.json --check-voice --open

# 4. Optional: Personal open-eye EAR baseline calibration (20s webcam session)
& $py scripts\calibrate_personal_ear.py --seconds 20 --output reports\local\my_ear_fit.json

# 5. Live webcam run with EAR + operational tiers + local SmolLM2 LLM voice + HTML report
.\run_marvel.cmd --ear-only --fatigue-tiers --voice llm --report --open-report

# 6. Live webcam run with all 3 modes (EAR + CNN + Fusion) + tiers + local LLM voice
#    (uses local MRL ONNX until rgb_v1.onnx + rgb_v1.onnx.json are copied into models\exports\)
.\run_marvel.cmd --profile configs\local-mrl-laptop.json --fatigue-tiers --voice llm --report --open-report

# 7. Once rgb_v1.onnx + rgb_v1.onnx.json from MARVEL-Desktop.zip are placed in models\exports\:
.\run_marvel.cmd --fatigue-tiers --voice llm --report --open-report
```

## Exporting to Jetson Nano later

Follow [JETSON_SWITCH.md](JETSON_SWITCH.md). When running with a local
`llama.cpp` server (`llama-server`) or paired laptop over the local network,
switch only the voice flags without changing any vision or cognition code:

```bash
python3 scripts/monitor.py --config configs/local-nano.yaml --fatigue-tiers \
  --voice llm --voice-backend local_chat \
  --voice-endpoint http://127.0.0.1:8080/v1/chat/completions \
  --voice-model-name smollm2-360m-q4
```

## Honest remaining hardware / study gates

* Physical Jetson Nano + Raspberry Pi NoIR Camera V2 + speaker + GPIO circuit verification.
* Placing the team's trained `models/exports/rgb_v1.onnx` and `rgb_v1.onnx.json` from `MARVEL-Desktop.zip` for the RGB baseline profile `phase1.c08667da`.
* Independent blinded participant recording, human interval annotation (`scripts/review_events.py`), and event accuracy scoring (`scripts/evaluate_events.py`, `scripts/evaluate_study.py`).
