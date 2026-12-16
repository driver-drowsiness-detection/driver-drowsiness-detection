# MARVEL for a Windows laptop or PC

Use this research prototype at a stationary desk. It reports visible eye closure. It cannot determine whether someone is safe to drive. A speaker call can succeed on a muted computer. Check the actual sound separately.

## Start here

Use `MARVEL-Desktop.zip` for local research. Check the startup line for `phase1.c08667da`. This release keeps the RGB weights and adds reporting, review and integrity checks. Keep each kit in its own directory.

On the development laptop, double click `run_marvel.cmd`. On another Windows PC, extract the whole transfer ZIP to a writable directory. Install Python 3.11 x64 with the Windows launcher, run `setup_marvel.cmd` once with internet access, then `run_marvel.cmd`. Keep the models and their metadata together. Training and a GPU are optional for inference.

Double click `check_marvel.cmd` first. It runs without a webcam or sound and opens a local report. It checks the model files, a blank input, the CNN response to a known numeric input and three timers using scripted scores. An extracted kit also checks its file manifest. Run this check on an unchanged copy. Use a separate local configuration file for any changes.

The live launcher starts the camera immediately. Focus the preview and press Q or Escape to exit. The default is a tone for EAR alerts, with all three modes visible. Look at the camera in even light. A normal blink should clear before the timer expires. Test only while seated away from a vehicle.

Double clicking the live launcher opens the completed HTML report in the default browser. When passing arguments, add `--report` to save it or `--open-report` to also open it. A JSON summary and the report sit beside the raw log under `reports/local`. A silent headless replay needs no display. See [the acceptance record](ACCEPTANCE.md) for measured limits.

```powershell
.\run_marvel.cmd
.\run_marvel.cmd --seconds 30 --silent
.\run_marvel.cmd --mode fusion
.\run_marvel.cmd --mode cnn
.\run_marvel.cmd --ear-only
.\run_marvel.cmd --video "C:\clips\reviewed.mp4" --silent
.\run_marvel.cmd --voice fixed
.\run_marvel.cmd --frames "data/raw/camera/new01/frames.csv" --silent --headless --report
```

Each command is a separate run. CNN and fusion are experiments. EAR only skips the neural eye classifier and still needs the face landmarker. The rolling coverage number starts near zero because the denominator is a full minute. Unknown eyes and gaps reduce coverage.

| Display | Meaning |
| --- | --- |
| OPEN | Both eyes are currently classified open |
| CLOSURE_PENDING | Both classified closed, still timing |
| ALARM | The selected timer reached 1.5 seconds and awaits 0.5 seconds of reopening |
| UNKNOWN | An eye is unusable, the eyes disagree, or the face or camera is unavailable |
| MAR | Mouth aspect ratio, recorded separately from the alert decision |

An unavailable observation interrupts confirmation. A previous alarm can remain unresolved while the current display is UNKNOWN. A new track ends the old episode without claiming recovery. An unavailable event after two seconds is logged separately. It does not play the closure tone.

## Local files

The launcher prints a new path under `reports/local`. The monitor records timing, model identity, estimates and events in JSONL. It does not save camera images. Speech can create local WAV files. Treat logs and recordings as private. The separate recorder explicitly saves PNGs.

The launcher prefers `.venv-cognition` and otherwise uses `.venv-perception`. For the following commands set the interpreter once from the project root.

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'
if (!(Test-Path $py)) { $py = '.\.venv-perception\Scripts\python.exe' }
& $py scripts/jetson_check.py cnn
& $py scripts/jetson_check.py tone
.\run_marvel.cmd --seconds 30 --silent --output reports/local/check01.jsonl
& $py scripts/profile_runtime.py reports/local/check01.jsonl reports/local/check01.json
& $py scripts/timeline.py reports/local/check01.jsonl reports/local/check01.svg
```

Choose new output names for each run. Open the SVG in a browser. Hover over a bar for timestamps. The red marks represent closure events. [Example timeline](assets/rgb_camera_timeline.svg).

For a completed log without a report run `& $py scripts/session_report.py reports/local/check01.jsonl`. A report without labels describes decisions and timing. See [the interval review guide](learn/event-review.md) to record a new session, review it without predictions, score it and combine different sessions. The separate recorder saves identifiable images after Space. Keep all of those files private.

## Change the camera or fit

1. Copy `configs/runtime.yaml` to `configs/local-laptop.yaml`. Change the integer `capture.source` from 0 to the desired camera index. Keep the normalized region in left, top, right, bottom order. Run `.\run_marvel.cmd --config configs/local-laptop.yaml`.
2. Use a reviewed calibration session to personalize the geometric threshold. The bundled fit comes from one participant. The optional commands below require the full repository. Record only a consenting stationary participant. Space starts capture. Review both eyes independently and mark unclear frames uncertain. Keep the same camera settings for capture, preparation and runtime.
3. The fit is experimental. Check it on separate sessions before interpreting performance. Prompts and predictions are never labels.

```powershell
& $py scripts/record_camera_session.py data/raw/camera/new01 --subject-id person01 --source 0
& $py scripts/review_camera_session.py data/raw/camera/new01/review.csv --reviewer-id reviewer01 --split calibration
& $py scripts/prepare_dataset.py data/raw/camera/new01/human_reviewed.csv models/face_landmarker.task data/processed/new01_crops data/processed/new01.csv
& $py scripts/calibrate_scores.py data/processed/new01.csv models/calibration/new01.json
.\run_marvel.cmd --ear-fit models/calibration/new01.json
```

For a custom region or quality configuration also pass the same `--config` path to preparation and monitoring. The fit must contain observable open and closed eyes. A different landmark hash, region or quality policy invalidates it.

## Optional local language model

On the development laptop use `.\run_marvel.cmd --voice llm`. The worker can take time to initialize. A fixed phrase is available if generation fails or its text is rejected. A recovered episode can cancel stale speech. The tone remains independent. For a separate Windows installation use the full checkout and a dedicated environment with PyTorch, `environments/windows-voice.txt` and `scripts/download_voice_model.py`. The small transfer kit excludes these weights and training tools. Fixed Windows speech works without the language model.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Camera fails to open | Close competing camera apps, allow desktop camera access and verify the configured index |
| No valid face | Face the lens, improve light, remove obstructions and keep one face in the region |
| Missing or changed asset | Restore the matching transfer kit. A source checkout excludes model binaries. Run `scripts/download_landmarker.py` and use `--ear-only` for a geometry demo |
| No sound | Check Windows output routing and volume, run the tone probe and inspect actuation records |
| Model starts but inference looks wrong | Inspect the timeline and calibration labels. Do not relax freshness or quality checks to force a decision |
| Video time error | Use media with strictly increasing timestamps or replay the native recorder CSV |
| Setup conflicts | Use a separate extracted folder. Never mix multiple OpenCV wheels in one environment |

See [Jetson switch](JETSON_SWITCH.md), [decisions](RGB_GENERALIZATION.md), [learning guide](learn/rgb-generalization.md) and [aggregate measurements](evidence/rgb_transfer.json).
