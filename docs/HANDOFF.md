# MARVEL teammate handoff

Work from `cnn-generalization`. The Windows prototype compares eye aspect ratio (EAR), a trained RGB convolutional neural network (CNN) and weighted fusion. It measures visible eye closure during stationary experiments. The next priority is a blinded evaluation on a new participant. The Jetson Nano and NoIR camera still need physical testing.

## Start here on Windows

For a fresh checkout use PowerShell, Python 3.11 x64 with the Windows launcher, and internet access for setup. If you already have the repository, save your work, fetch `origin` and switch to `cnn-generalization` instead of cloning again.

```powershell
git clone --branch cnn-generalization --single-branch https://github.com/driver-drowsiness-detection/driver-drowsiness-detection.git
Set-Location driver-drowsiness-detection
.\setup_marvel.cmd
$py = '.\.venv-perception\Scripts\python.exe'
& $py -m pytest -q tests/test_event_review.py tests/test_session_report.py tests/test_phase1_runtime.py
```

**With GitHub files alone**, setup downloads the face landmark model. Run the following for a silent webcam check at a desk. Press Q or Escape to finish early. The log and report go to `reports/local`.

```powershell
.\run_marvel.cmd --ear-only --silent --seconds 30 --report
```

**For all three methods**, obtain the project's authorized local `MARVEL-Desktop.zip` separately. The ZIP, trained weights, recordings, language model and private reports are excluded from Git. Keep these assets private and respect the [research terms](RGB_GENERALIZATION.md#sources-and-handling). The ZIP SHA256 for the desktop build is `A126FB2C61E63F43AE77904C4C5928520F2ACDCDB9B46E3335863E93AF40AB1D`.

Extract the kit into a separate folder. For development, copy only `models/exports/rgb_v1.onnx` and `models/exports/rgb_v1.onnx.json` into the same relative paths in the checkout. Keep the tracked [profile](../configs/phase1.json) and [comparison settings](../configs/phase1-comparison.json). If you lack the kit, the [training guide](RGB_GENERALIZATION.md#repeat-in-a-full-checkout) explains how to build a separate profile from authorized data.

```powershell
& $py scripts/check_marvel.py
.\run_marvel.cmd --silent --report
```

The first command checks both real models and runs a scripted timer demonstration without opening the camera. Expect a blank image to return no face, a CNN ramp logit near 5.34667, one alert at 4.5 s, recovery at 6 s and monitoring unavailable at 9 s in each mode. The second command opens the camera. For the live tone and automatic browser report, double click `run_marvel.cmd`.

## What changed

| Commit | What we built | Where to continue |
| --- | --- | --- |
| [03da2fd](https://github.com/driver-drowsiness-detection/driver-drowsiness-detection/commit/03da2fd) | Connected camera capture, landmark quality checks, three independent timers, replay, audio and optional speech. | [Runtime](../src/marvel/runtime.py), [controller](../src/marvel/cognition/trigger.py), [Windows guide](RUN_MARVEL.md) |
| [d94a581](https://github.com/driver-drowsiness-detection/driver-drowsiness-detection/commit/d94a581) | Investigated infrared to webcam transfer failure. Trained an RGB classifier using CEW and RT BENE, exported ONNX and checked inference parity. | [Model experiments](RGB_GENERALIZATION.md), [training script](../scripts/train_rgb.py) |
| [b14c325](https://github.com/driver-drowsiness-detection/driver-drowsiness-detection/commit/b14c325) | Added one frame of decoding ahead, image fingerprints, blind interval review, study scoring, offline checks, HTML reports and cross machine replay comparison. | [Reporting](learn/session-report.md), [interval review](learn/event-review.md), [acceptance record](ACCEPTANCE.md) |

```mermaid
flowchart LR
    A[Camera or recording] --> B[Face and eye quality checks]
    B --> C[EAR]
    B --> D[RGB CNN]
    C --> E[Weighted fusion]
    D --> E
    C --> F[Separate timer for each mode]
    D --> F
    E --> F
    F --> G[Selected warning source]
    F --> H[Log and report]
    A --> I[Independent review of original recording]
    H --> J[Event scoring]
    I --> J
```

## Decisions to preserve for the next comparison

* Keep profile `phase1.c08667da` as the baseline. EAR controls the tone. Fusion uses 75% mapped EAR and 25% CNN. All three methods run on the same frames.
* Both eyes must agree. Unknown observations or gaps over 0.25 s interrupt confirmation. Closure takes 1.5 s and reopening takes 0.5 s. Mouth aspect ratio is logged separately.
* The previous infrared CNN found 0 of 16 reviewed closed webcam pairs. RGB found 10, EAR 11 and fusion 12. All three current methods had zero false closures among 98 reviewed open pairs. These samples came from one calibration participant. Keep that person in calibration.
* The [five weight comparison](learn/fusion-validation.md) found that 75% CNN weight reduced false closures from 39 to 3 on 373 CEW validation photos but found five fewer closed faces. Treat it as a candidate for a separate experiment. Keep the baseline unchanged while collecting new evidence.
* The development suite passed 281 tests with the landmark model enabled. The full suite uses the training and export dependencies in [the CI workflow](../.github/workflows/cnn.yml). The smaller command above checks the runtime and review tools.
* The final paced replay processed 17,390 frames over 608.85 media seconds with 31.75 ms scheduling lag at the 95th percentile. All three histories matched across runs. This repeated a single recording ten times. The optional language model fell back to fixed wording in the speech check. Physical audibility remains unverified.

## What to do next

1. **Reproduce the baseline.** Run the checks above. Inspect the live overlay and HTML layout and verify the actual speaker at a desk. Record the profile ID, machine details and any failures. The previous automation verified report content but did not visually inspect the browser layout or operate the review window.
2. **Collect one independent validation session.** Follow the [record, review and score instructions](learn/event-review.md#run-it-on-windows) with a consenting new participant and a stable anonymous ID. Use the recorder, which saves original images only after Space. Keep the reviewer away from predictions. Finish the human interval export before running the detector on this recording.
3. **Report the denominators.** Compare detected and missed events, duplicates, false alerts, observed negative seconds, time coverage and delay for each mode. Include normal blinking and negative time. Keep test participants separate from model selection. Commit only reviewed, shareable aggregate findings.
4. **When the board is available**, follow [the Jetson checklist](JETSON_SWITCH.md). Save the inventory before changing dependencies. Check the camera, speaker and ONNX graph separately, then compare a shared authorized replay with [compare_replays.py](../scripts/compare_replays.py). Record any blocker, temperatures, memory and decision age.

The first useful deliverable is an independent validation report for the frozen profile. Driving performance, event recall on unseen users and physical Nano compatibility remain open.
