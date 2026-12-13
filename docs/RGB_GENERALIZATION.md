# Webcam CNN investigation and decision record

13 December 2026 | branch `cnn-generalization` | current profile `phase1.c08667da`

The old CNN detected 0 of 16 reviewed closed pairs. The new CNN detected 10. Fusion detected 12, one more than EAR. Use the [launcher guide](RUN_MARVEL.md) for a stationary demonstration. [Aggregate measurements](evidence/rgb_transfer.json) include the split hashes, both training histories, threshold diagnostics, confusion counts, replay events and export test. See the [code walkthrough](learn/rgb-generalization.md).

## What went wrong

The original MRL network learned from infrared crops. The laptop supplies visible light images with different exposure, cropping and detail. Scaling grayscale brightness to the range 0 to 1 preserved that difference. There was already a warning in [the earlier experiment](PHASE1_DECISIONS.md) where MRL accuracy fell from 93.53% on validation subjects to 72.47% on test subjects.

Here each score estimates closure. On 228 reviewed eyes, the old network gave the typical closed eye a **lower** score than the typical open eye. For any single global cutoff that finds at least 29 of 32 closed eyes, it would also call at least 193 of 196 open eyes closed. A positive temperature rescales logits monotonically and cannot repair that ordering.

| Frozen model on the same webcam crops | Median open | Median closed | Eye ROC AUC | Eye decisions changed after simulated 30% darkening |
| --- | ---: | ---: | ---: | ---: |
| Original MRL grayscale | 0.12251 | 0.00681 | 0.229 | 55 / 228 |
| Old architecture trained on the public mix | 0.66429 | 0.88952 | 0.794 | 9 / 228 |
| New RGB | 0.00011 | 0.99670 | 0.924 | 2 / 228 |

The grayscale control found 15 closed pairs but falsely called 72 of the 98 open pairs closed. Simply changing the data while keeping the small old network and its brightness scaling was inadequate here. As a second check, removing color from the new model's inputs kept 10 detections, added one false closure and increased unknown pairs from 8 to 17. Color alone cannot explain the gain. Exposure sensitivity, sampling, architecture and normalization are plausible contributors. The experiment does not isolate every contribution. Simulated darkening is a sensitivity check and cannot reproduce real low light noise.

## Decisions in order

| Step | Choice | Reason and cost |
| --- | --- | --- |
| 1 | Preserve `configs/phase1-mrl.json`, the previous graph and recording. | Replaying identical inputs isolates changes to the classifier. The camera session was already used for EAR fitting. It can diagnose behavior but cannot establish generalization to new people. |
| 2 | Use CEW normalized faces and natural paired eye crops from ten RT BENE participants. | CEW gives face variation and runtime crop geometry. RT BENE adds paired color images over time. Neither supplies independent local alert intervals. The selected RT archives exclude glasses. |
| 3 | Group before training. | Assign RT participants 1, 2, 3, 4, 7 and 12 to fitting, 15 and 16 to validation, 0 and 5 to test. For CEW use SHA256 buckets 70/15/15 on open identity hints or closed source image groups. Reject duplicate resized eye bytes across partitions. Cross class identity matches and near duplicates remain possible. |
| 4 | Use public labels as weak supervision. | Both eyes inherit a face class or pair label. Drop RT disagreements marked 0.5. Exclude 34, 13 and 8 CEW pairs with failed crops from training, validation and test caches respectively. Keep all 366 test faces for the full system comparison, including failures. |
| 5 | Limit training opens to 1,500 per RT participant and keep every agreed blink. | Dense adjacent open frames otherwise dominate. Retain natural prevalence for validation and testing. Fitting uses 1,650 CEW plus 9,798 RT pairs, or 22,896 eye crops. Validation uses 6,719 pairs. No webcam crop supplies gradients or chooses an epoch. |
| 6 | Train a control and an RGB candidate from scratch. | Both use the same sampler, optimizer, schedule and augmentation. Each batch draws 32 eyes from each combination of dataset and class, cycling RT participants. Sampling uses replacement. Augment with horizontal reflection, small rotations, translations, scale changes, blur, brightness, contrast and noise. |
| 7 | Normalize each channel per crop and retain coarse spatial features. | Subtract each channel mean and divide by its standard deviation with a 12 pixel intensity floor. This limits amplification in flat images. Three convolution blocks keep a 2 by 4 grid before the final linear classifier. Local position can help distinguish eyelids from eyebrows. |
| 8 | Select by validation loss alone. | RTX 3050, seed 73, AdamW, weight decay 0.001, cosine learning rate 0.0015 to 0.0001, 24 epochs of 128 batches of 128. Average binary cross entropy equally across classes within each source, then equally between CEW and the mean RT participant. RGB minimum 0.229852 at epoch 23. Control minimum 0.506863 at epoch 11. CUDA repeats may differ. |
| 9 | Keep the comparison fixed. | CNN cutoff 0.5, temperature 1, EAR cutoff 0.24647, CNN weight 25%, fusion cutoff 0.5, confirmation 1.5 s and recovery 0.5 s. Keep EAR as the default sound source. A one frame advantage for fusion on the calibration user is weak evidence for changing it. |
| 10 | Export ONNX opset 11 and verify Desktop OpenCV. | Across 300 stratified validation crops there were zero decision differences and maximum absolute logit discrepancy 0.00001526. Keep the legacy exporter for this graph despite two deprecation warnings. The physical Nano and its NoIR camera still require separate checks. |

## Paired results

A true positive requires both eyes closed according to the mode. A disagreement or invalid observation yields UNKNOWN. Recall counts all labelled closures, including abstentions. Coverage is the fraction of all pairs with a decision. The 114 webcam pairs include 16 closed and 98 open. Five other sampled pairs were uncertain and excluded.

| Webcam method | Detected / 16 | Called open | Unknown closed | False closed / 98 | Unknown open | Recall | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EAR, either run | 11 | 1 | 4 | 0 | 0 | 68.75% | 96.49% |
| MRL CNN | 0 | 14 | 2 | 2 | 37 | 0% | 65.79% |
| RGB CNN | 10 | 3 | 3 | 0 | 5 | 62.50% | 92.98% |
| Original fusion | 11 | 1 | 4 | 0 | 0 | 68.75% | 96.49% |
| RGB fusion | 12 | 1 | 3 | 0 | 0 | 75.00% | 97.37% |

On the 104 samples where all three current methods decided, EAR and fusion each caught 10 of 11 closures. CNN caught 9. Fusion's extra detections in the full table come from cases where another method abstained. Sparse reviewed images can include multiple samples from a single closure.

| CEW test faces | Detected / 179 | Called open | Unknown closed | False closed / 187 | Unknown open |
| --- | ---: | ---: | ---: | ---: | ---: |
| EAR | 170 | 0 | 9 | 42 | 19 |
| MRL CNN | 18 | 131 | 30 | 3 | 10 |
| RGB CNN | 164 | 0 | 15 | 1 | 9 |
| Fusion, either run | 170 | 0 | 9 | 38 | 20 |

CEW test groups were excluded from this fit. The earlier project had evaluated the full release. Identity overlap is unresolved and open and closed images have different source collections. The low CNN false positive count here may depend on source cues. The fixed fusion still gives considerable weight to geometry.

| RT BENE test participant | Agreed pairs | MRL detected | RGB detected | RGB false closed | RGB unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | 12,865 | 14 / 931 | 860 / 931 | 13 / 11,934 | 106 |
| 005 | 5,355 | 8 / 110 | 96 / 110 | 16 / 5,245 | 290 |

The new CNN caught 956 of 1,041 blink pairs across two held out people. Participant 000 contributes most of the positives. Eye crops alone lack full face landmarks, so only CNN comparisons apply here. For the RT grayscale baselines, luminance is calculated after RGB resize. Historical grayscale camera inference converts before resize. The webcam comparison uses each model's deployed transform.

## What happened over time

![One minute of predictions with closure and recovery](assets/rgb_camera_timeline.svg)

Both replays had identical frame times and EAR measurements for all 1,739 frames over 59.985 seconds. The old CNN emitted two monitoring unavailable events and no closure. In the new replay all three modes alerted at 18.735 s. EAR and fusion recovered at 19.828 s. CNN recovered at 21.453 s. We lack continuous independent truth for that interval. The CNN made decisions on 1,570 frames, up from 1,184. EAR decided on 1,682 and fusion on 1,695.

Unpaced laptop replay processed 38.22 frames per second. Perception through decision took 20.29 ms at p95. This excludes camera latency and audio. A separate 61 frame scripted test used repeated stills. All methods ignored the short blink, alerted once after 1.5 s of closure and recovered. The isolated test suite passed 255 tests. Real event recall, false alarms per hour and unseen webcam participants remain open. Use the [independent annotation protocol](PHASE1_DECISIONS.md#independent-event-evaluation-protocol) before operating point changes.

## Sources and handling

* [CEW authors and terms](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html). F. Song, X. Tan, X. Liu and S. Chen, Eyes Closeness Detection from Still Images with Multi scale Histograms of Principal Oriented Gradients, Pattern Recognition, 2014. Use the authorized 100 by 100 face release for research. Keep the images and direct download links private.
* [RT BENE release](https://zenodo.org/records/3685316) and [label definitions](https://open.qcr.ai/dataset/rt_bene_dataset/). K. Cortacero, T. Fischer and Y. Demiris, RT BENE, ICCV Workshops, 2019. CC BY NC SA 4.0. The loader verifies published MD5 digests, decodes selected pairs, resizes them and records SHA256 hashes.
* Keep trained artifacts and the transfer kit local for noncommercial research. The Git branch excludes weights, raw data, personal paths and recordings. Check permissions before any redistribution.

## Repeat in a full checkout

Use Python 3.11, the perception lock, `environments/windows-training-gpu.txt` and `environments/windows-export.txt`. For CPU use `environments/windows-training.txt` and set the device to `cpu`. The command examples use fresh output names. A cache manifest includes the local review queue digest, so reuse the original cache with existing checkpoints. For a new cache train both models again.

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'
$device = 'cuda'
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$cew = 'data/raw/cew/normalized/dataset_B_FacialImages'
$cache = 'data/processed/rgb_repeat'
$ck = 'models/checkpoints/repeat'
$net = 'models/exports/rgb_repeat.onnx'
New-Item -ItemType Directory -Path $ck
& $py scripts/download_landmarker.py
& $py scripts/download_rt_bene_pilot.py --rgb
& $py scripts/inspect_cew_release.py $cew reports/local/cew_repeat --task models/face_landmarker.task
& $py scripts/prepare_rgb.py reports/local/cew_repeat $cache
& $py scripts/train_rgb.py $cache "$ck/rgb_v1.pt" --device $device
& $py scripts/train_rgb.py $cache "$ck/rgb_control.pt" --control --device $device
& $py scripts/export_onnx.py "$ck/rgb_v1.pt" $net
& $py scripts/check_onnx.py $cache "$ck/rgb_v1.pt" $net reports/local/parity_repeat.json
& $py scripts/build_profile.py $net reports/local/parity_repeat.json reports/local/profile_repeat.json
```

The proposed profile stays separate. To evaluate it with the launcher in a separate checkout, retain a copy of the active profile and install the matching proposed file at `configs/phase1.json`. To reproduce the old baseline use `configs/phase1-mrl.json` and its matching assets there. The following steps require local reviewed data. The three checkpoint diagnostic also needs the preserved MRL weights. Running it again on these same subjects is a reproduction check.

```powershell
$frames = 'data/raw/camera/local_user_001_2026_11_09_session_02/frames.csv'
$review = 'data/processed/camera_user_001_session_02_prepared.csv'
Copy-Item models/checkpoints/mrl_phase1.pt $ck
& $py scripts/diagnose_transfer.py $cache $review reports/local/diagnosis_repeat.json --checkpoints $ck --device $device
& $py scripts/monitor.py --frames $frames --headless --silent --output reports/local/run_repeat.jsonl
& $py scripts/compare_faces.py --reviewed $review reports/local/run_repeat.jsonl $frames reports/local/pairs_repeat.json
& $py scripts/compare_faces.py --cew $cew --split test reports/local/cew_repeat.json
& $py scripts/profile_runtime.py reports/local/run_repeat.jsonl reports/local/timing_repeat.json
& $py scripts/timeline.py reports/local/run_repeat.jsonl reports/local/timeline_repeat.svg
$env:MARVEL_TEST_MODEL = (Resolve-Path models/face_landmarker.task).Path
& $py -m pytest -q -ra
& $py scripts/package_runtime.py dist/repeat.zip
```

A new kit uses the active profile. Keep historic evidence identified by its model hash. Follow [Jetson switch](JETSON_SWITCH.md) on the actual device.
