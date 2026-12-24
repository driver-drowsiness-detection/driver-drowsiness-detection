# Phase 1 decisions and reproducible checks

Historical MRL run. These numbers and the all CEW command apply to the original profile preserved in `configs/phase1-mrl.json`. Use the [RGB record](RGB_GENERALIZATION.md) for the active launcher, split restrictions and current kit.

12 December 2026. Work began on `runtime-integration` from `0b2e0bd`. Scope follows the Phase 1 design in this repository. The desktop application is a stationary research demonstration. The original Jetson Nano remains a separate deployment target.

## Decision record

| Step | Choice | Evidence and tradeoff |
| --- | --- | --- |
| 1 | Preserve existing integration and recordings | Existing capture, landmark, temporal, audio and local language components already communicated through typed records. Kept the local logger edit separate. Replay tools explicitly reject a reused filename. |
| 2 | Refit the small EyeCNN on the existing MRL split | 84,898 eye images, 37 people. Audited images and exact duplicates across partitions. Kept 25 subjects for gradients, four for calibration, four for selection and four for the final test. No webcam images supplied CNN gradients. |
| 3 | Use the same architecture and recipe | Grayscale 64 by 32, seed 7, ten epochs, Adam at 0.001, batch 32, binary cross entropy with logits, RTX 3050. Epoch ten attained 0.169169 validation loss against 0.174283 for the prior model. Same seed yielded different values, so the difference is insufficient to establish a general gain. |
| 4 | Select by minimum validation loss before the test | Keep both checkpoints. Freeze raw sigmoid cutoff 0.5 and temperature 1 for the fixed comparison. Run temperature analysis separately. Check the saved partition hash and exclude training and selection subjects from final scoring. Future changes need new independent data for another untouched test claim. |
| 5 | Export ONNX opset 11 for OpenCV DNN | Keeps PyTorch out of desktop inference. Require 100 stratified validation comparisons with zero changed decisions and no logit tolerance failures. Bind the graph, metadata, calibration settings and landmark asset by digest. |
| 6 | Refit EAR on one reviewed participant | 228 observable eyes out of 238. The fitted slope is negative. The demo cutoff 0.24647 approximates the mapping midpoint. A separately supplied local fit uses its exact midpoint. No population claim follows from this fit. |
| 7 | Keep all modes, select EAR for sound | The previous infrared classifier recovered zero of 16 bilateral closures on the reviewed RGB frames. EAR recovered 11. A fixed 25% CNN weight limits influence in the exploratory fusion comparison. This weight is a deliberate experimental choice. There is no independent camera validation split to tune it. |
| 8 | Measure time on the source clock | Both eyes must agree. Closure requires 1.5 seconds. Recovery takes 0.5 seconds. Unknown samples and gaps over 0.25 seconds reset pending confirmation. A rolling 60 second binary proxy needs 80% coverage. This is not a physical P80 measurement. |
| 9 | Preserve timing and privacy | Replay original PNGs and timestamps directly. Store decision metadata locally. The optional timeline contains relative times and states. Review queues, raw paths, recordings and voice weights stay out of the kit. |
| 10 | Separate event evidence from classification | Compare all usable reviewed bilateral pairs. Exclude five uncertain pairs. CEW contributes source face classes only. Identity overlap is unresolved. No manufactured per eye labels, blink timings or subject identifiers. Scripted QA measures implementation behavior only. |
| 11 | Keep tone independent of speech | Windows and ALSA use a bounded worker. The optional offline model produced a sentence that failed the wording filter in the synthetic check. Windows SAPI rendered the fixed fallback. Physical speaker audibility remains unconfirmed. |
| 12 | Separate board probes from complete deployment | Older board interpreters can test capture, a deterministic ONNX input and sound independently. Preserve the system camera stack. Actual MediaPipe support, NoIR behavior and thermal limits are open. |

## Measured results for phase1.e8a3ba43

The [aggregate evidence](evidence/phase1.json) includes hashes, loss history, denominators, subject slices and coverage. The [timeline](assets/phase1_timeline.svg) shows all 1,739 captured frames.

| CNN split | Eyes | Correct closed | Correct open | False closed | Missed closed | Accuracy | Closed recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MRL validation | 16,263 | 8,206 | 7,004 | 533 | 520 | 93.53% | 94.04% |
| MRL final test | 3,701 | 1,394 | 1,288 | 469 | 550 | 72.47% | 71.71% |

Temperature 2.00869 lowered calibration negative log likelihood from 0.3208 to 0.2524 but worsened validation from 0.1692 to 0.2241. Kept the raw score. Subject s0026 recovered just 176 of 409 closed test eyes. No test results were used to adjust the weights or cutoffs. PyTorch and OpenCV had zero classification differences on 100 validation and 3,701 test eyes. Conversion fidelity does not resolve classification error.

| Source and method | Closed detected | Closed called open | Unknown closed | Open called closed | Unknown open |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reviewed webcam EAR | 11 / 16 | 1 | 4 | 0 / 98 | 0 |
| Reviewed webcam CNN | 0 / 16 | 14 | 2 | 2 / 98 | 37 |
| Reviewed webcam fusion | 11 / 16 | 1 | 4 | 0 / 98 | 0 |
| CEW EAR | 1,137 / 1,192 | 2 | 53 | 257 / 1,231 | 149 |
| CEW CNN | 70 / 1,192 | 951 | 171 | 12 / 1,231 | 46 |
| CEW fusion | 1,135 / 1,192 | 2 | 55 | 231 / 1,231 | 126 |

The reviewed webcam frames belong to the EAR calibration participant. CEW consists of still photos with source face classes. Both checks expose failures. Neither can establish general driving performance. The default EAR threshold can also overcall closure, particularly on CEW. The CNN should remain a comparison mode until independently reviewed target data supports using it.

### Execution checks

* A clean Windows setup completed. The extracted runtime reproduced the 61 sample scripted test using the new environment without PyTorch. The full development suite passed 248 tests with the real landmark asset enabled.
* The final headless webcam run processed 328 frames in 12.02 seconds at 27.28 frames per second, including startup. The p95 read completion to decision age was 32.69 ms. There were 309 valid face frames, 18 invalid eye frames, one frame with no face and one separate startup heartbeat. A short live check cannot establish accuracy.
* The scripted test ignored a 200 ms blink. EAR and fusion alerted at 4.0 seconds after a 2.5 second onset and recovered at 5.5 seconds. CNN missed the event. Switching the selected source and pacing preserved all 61 samples’ observations, states and event kinds. The Windows playback call completed once.
* The initial paced endurance run used the earlier graph 19e1bb58. It processed 17,390 frames in 608.87 wall seconds by repeating the original recording ten times with explicit one second gaps. Its p95 scheduling lag was 53.88 ms, maximum 639.19 ms and final lag 21.75 ms. A sampled process peak working set was 158,887,936 bytes. The first pass matched a separate unpaced replay on all 1,739 samples. This is repeated workload evidence only.
* The selected graph e8a3ba43 completed the same 17,390 frames unpaced in 398.61 wall seconds, spanning 608.85 media seconds. Processing from perception through decision took 21.24 ms at p95. After allowing for the deliberate time offsets, all observations, states and event kinds matched the single run. EAR and fusion each alerted once and recovered once per pass. CNN reported monitoring unavailable twice per pass. A separate 248 test run passed with only branch files and the landmark asset.
* The previous model and selected model profiles are separated by graph hash. The event gate for independent human interval labels remains open. Another operator and a physical board have yet to reproduce the demonstration.

## Reproduce training in a full checkout

Use the Windows training environment with `environments/windows-training-gpu.txt`, the perception lock and `environments/windows-export.txt`. CPU training can use `environments/windows-training.txt` and `cpu`. The examples assume the existing authorized MRL manifest. With fresh data, first run `scripts/prepare_mrl_dataset.py` on the original archive and a fresh output CSV. The importer expects the extraction directory to be absent. Use new names for all outputs.

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$m = 'data/processed/mrl_manifest_v1.csv'
$ck = 'models/checkpoints/another.pt'
$net = 'models/exports/another.onnx'
& $py scripts/train_cnn.py $m $ck 10 cuda
& $py scripts/export_onnx.py $ck $net
& $py scripts/check_onnx.py $m $ck $net reports/runs/another_parity.json
& $py scripts/calibrate_cnn.py $m $ck reports/runs/another_calibration.json cuda
& $py scripts/build_profile.py $net reports/runs/another_parity.json reports/runs/another_profile.json
```

Compare validation loss before changing `configs/phase1.json`. Retain the old profile, inspect the proposed file and adopt it only for a named experiment. The profile builder expects this repository’s comparison mapping and the original landmark model. The command used for the selected model’s final partition was `python scripts/evaluate.py data/processed/mrl_manifest_v1.csv models/checkpoints/mrl_phase1.pt test reports/runs/phase1_mrl_test.json cpu`. Repetition on the same data is a reproducibility check. Do not use these test numbers to choose the next model.

## Reproduce camera and transfer checks

```powershell
$frames = 'data/raw/camera/local_user_001_2026_11_09_session_02/frames.csv'
$review = 'data/processed/camera_user_001_session_02_prepared.csv'
& $py scripts/monitor.py --frames $frames --headless --silent --output reports/local/replay01.jsonl
& $py scripts/compare_faces.py --reviewed $review reports/local/replay01.jsonl $frames reports/local/pairs01.json
& $py scripts/compare_faces.py --cew data/raw/cew/normalized/dataset_B_FacialImages reports/local/cew01.json
& $py scripts/monitor.py --frames $frames --headless --silent --passes 10 --paced --output reports/local/long01.jsonl
& $py scripts/profile_runtime.py reports/local/long01.jsonl reports/local/long01.json
& $py scripts/make_rehearsal.py $review reports/local/fixture01
& $py scripts/monitor.py --synthetic --frames reports/local/fixture01/frames.csv --headless --output reports/local/qa01.jsonl
& $py scripts/evaluate_events.py reports/local/qa01.jsonl reports/local/fixture01/labels.json reports/local/events01.json
$env:MARVEL_TEST_MODEL = (Resolve-Path models/face_landmarker.task).Path
& $py -m pytest -q -ra
```

CEW attribution follows F. Song, X. Tan, X. Liu and S. Chen, Eyes Closeness Detection from Still Images with Multi scale Histograms of Principal Oriented Gradients, Pattern Recognition, 2014. See the repository dataset access record for research terms. The kit excludes the source data.

## Independent event evaluation protocol

**Current recorder workflow.** Follow [the interval review guide](learn/event-review.md). Current recording logs bind both the CSV and the ordered image bytes. Export a fresh review with the current tool for current runs. The CSV only protocol below describes historical logs. For a single video file the file digest still identifies its bytes.

Use a completed single recording or video run and a separate JSON file from a reviewer who did not see predictions. Bind `source_sha256` to the log’s `recording_sha256` or `video_sha256`. The recorder digest identifies the CSV, so preserve the original PNGs as well. Supply `synthetic` as a boolean, `kind` as the label provenance and `intervals` as a chronological array of objects with `start`, `end` in seconds and `label`. Labels are `negative`, `closure_event` or `unscorable`. Cover every timestamp from the first through the last. Start is inclusive, end exclusive except for the last endpoint. Mark uncertain boundaries unscorable. Score with `python scripts/evaluate_events.py run.jsonl labels.json report.json`.

The first alert inside each closure interval counts once. Further alerts are duplicates. A negative interval alert is false. Unknown predictions remain in the missed event denominator. Observed negative hours include only adjacent known samples on one track within the allowed gap. Delay uses source time. The report lists processing time of the alert frame separately. A replay cannot measure exposure to audible output latency.

For a future independent stationary study, provisional engineering targets are at least 90% event recall, at most one false alert per observed negative hour, at least 90% observation coverage and p95 read completion to decision below 500 ms. These are design choices, not validated safety criteria. Report absolute counts, hours, uncertainty and participant slices. The available half second review samples do not establish continuous event labels or these rates.
