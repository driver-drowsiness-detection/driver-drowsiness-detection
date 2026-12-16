# MARVEL desktop acceptance record

16 December 2026 | RGB profile `phase1.c08667da` | Windows stationary research prototype

## Present the project in three minutes

1. Run `check_marvel.cmd`. The model probes run without the camera. The scripted trace shows a blink, a wink, a sustained closure, recovery and loss of observation. Explain that the trace uses invented scores.
2. Run `run_marvel.cmd` while seated at a desk. Point out the two measurements per mode and the three independent timers. EAR controls the tone. Cover the view briefly to demonstrate the unknown state. Q exits and requests the browser report.
3. In the report, compare how often each method had usable observations. Explain why an alert count cannot establish accuracy. For an audience without camera access use the [recorded calibration timeline](assets/rgb_camera_timeline.svg).

See [Windows setup and commands](RUN_MARVEL.md), [interval review](learn/event-review.md), [replay and reports](learn/session-report.md), [weight selection](learn/fusion-validation.md) and [Jetson handoff](JETSON_SWITCH.md).

## What the evidence supports

| Check | Measured outcome | Limit |
| --- | --- | --- |
| Clean source test | 281 tests passed with the real landmark model. Two deprecation warnings from the existing ONNX exporter. | The test environment was on the development laptop. |
| Model check | The RGB ramp produced 5.34667349. The real landmark detector returned no face on a blank image. | These are component probes. |
| Controller check | 101 scripted inputs per mode. Alert at 4.5 s, recovery at 6.0 s and monitoring unavailable at 9.0 s. | Artificial scores bypass classification. |
| Full scripted pipeline | 61 frames built from two reviewed stills. All three choices of sound source matched. The 0.2 s blink caused no alert. Onset at 2.5 s, alert at 4.0 s and recovery at 5.5 s. | Real inference on scripted inputs. No independent participants. |
| Recorded session | All modes alerted at 18.735 s in 1,739 frames over 59.985 s. EAR and fusion recovered at 19.828 s. CNN recovered at 21.453 s. | Calibration participant. Continuous event boundaries have no independent review. |
| Optional local voice | The CUDA language model generated a sentence that failed the wording rule. Windows SAPI rendered a 4.95 s fallback WAV. | Render only. No listener or physical audio check in this run. |
| Board | The kit contains environment, camera, ONNX and tone probes plus a replay comparison. | No physical Nano, NoIR camera, cooling, memory or speaker result. |

### Paired observations from the existing camera participant

Of 119 sampled frames, five lacked a usable bilateral human label. The remaining 114 have 16 closed pairs and 98 open pairs. The counts below include unknown predictions.

| Mode | Closed found | Closed called open | Closed unknown | Open called closed | Open unknown | Frames decided in complete replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EAR | 11 | 1 | 4 | 0 | 0 | 1,682 |
| RGB CNN | 10 | 3 | 3 | 0 | 5 | 1,570 |
| Fusion | 12 | 1 | 3 | 0 | 0 | 1,695 |

Keep the original detector settings frozen. On CEW validation, weighting CNN at 75% reduced false closures from 39 to 3 compared with 25%. It also reduced correct closed detections from 181 to 176. The [weight comparison](evidence/cew_validation_weights.json) is a still image diagnostic. The active fusion experiment stays at 25%. EAR retains the sound channel. The [RGB record](RGB_GENERALIZATION.md) explains training, weak labels and split limitations.

## Ten minute replay and decision consistency

The same 59.985 s clip was replayed ten times with one second gaps. The final run processed 17,390 frames across 608.85 seconds of media and took 608.89 seconds on the laptop. Each method emitted ten alerts and ten recoveries with no alarm left open. The recorded observations, states, alarm flags and event kinds matched across all 17,390 frames of the three runs. The full single pass also matched a separate clean source replay. Repetition checks stability and creates no new accuracy evidence.

| Implementation and selected mode | Processing p95 | Scheduling lag p95 | Final lag |
| --- | ---: | ---: | ---: |
| Initial sequential decoder with EAR | 27.77 ms | 6,630 ms | 8,616 ms |
| Sequential decoder with earlier clock start and fusion | 27.30 ms | 7,577 ms | 73 ms |
| One frame decoded ahead with CNN | 28.86 ms | 31.75 ms | 23 ms |

The final run peaked at 342.36 ms scheduling lag. The process peak working set observed through Windows was 162,451,456 bytes, about 155 MiB. Processing excludes image decoding. Scheduling lag includes waiting on disk and other workloads. Runs overlapped with different development tasks. They establish that the final run kept up under the observed conditions. They cannot isolate the speed gain due to prefetching. Live capture and audio latency require separate measurements.

To reproduce with an authorized recording, set `$py` as shown in the Windows guide and `$frames` to the path to its original CSV. Pick fresh output names.

```powershell
.\run_marvel.cmd --frames $frames --headless --silent --passes 10 --paced --mode cnn --output reports/local/long01.jsonl
& $py scripts/profile_runtime.py reports/local/long01.jsonl reports/local/long01.json
.\run_marvel.cmd --frames $frames --headless --silent --passes 10 --mode ear --output reports/local/long02.jsonl
& $py scripts/compare_replays.py reports/local/long01.jsonl reports/local/long02.jsonl reports/local/long_match.json
```

## Expectations for a new independent evaluation

| Situation | Expected behavior |
| --- | --- |
| Ordinary blink | A short closed span clears before 1.5 seconds. |
| Sustained bilateral closure | One event after 1.5 seconds of sampled confirmation. Another alarm needs recovery or a new track. |
| Wink or conflicting evidence | A disagreement between eyes yields unknown. |
| Talking | Mouth opening alone produces no closure event. |
| Head turn, occlusion, missing face | Unusable inputs yield unknown. Two seconds of unknown produce a distinct unavailable event. A missing frame cannot confirm recovery. |
| Reopened eyes | 0.5 seconds of valid opening resolves an active episode. |
| Track changes during alarm | The previous episode ends unresolved. |

These expectations guide tests. The table does not claim every physical condition has been observed.

## Remaining acceptance work

* G6 has a frozen experimental profile and a still photo comparison. A separate target camera validation group is needed before changing the fusion weight.
* G7 has replay, scoring and study tooling. Independent people, separate lighting and glasses conditions, continuous human intervals and meaningful negative exposure are still required. Keep subject IDs consistent across all recordings. Do not convert sparse labels or recording prompts into event labels.
* G8 requires a physical Jetson Nano with its intended camera and speaker. Measure thermal behavior and camera timing and compare the same private replay on both machines. Another operator still needs to reproduce the demonstration.

The provisional engineering targets in [the earlier decision record](PHASE1_DECISIONS.md#independent-event-evaluation-protocol) remain unverified for independent users. This prototype reports visible eye closure. It has no validated driving or medical use. Keep the kit local for noncommercial research.
