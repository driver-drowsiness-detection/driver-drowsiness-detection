# MARVEL eye closure monitor

**Continuing this work?** Start with the [teammate handoff](docs/HANDOFF.md) for the branch history, setup from GitHub, model files and first validation task.

**Windows research demo, 16 December 2026.** On the prepared laptop double click `check_marvel.cmd` for a silent offline check. Double click `run_marvel.cmd` for the live preview. Press Q or Escape to exit and open the report. Use this prototype for stationary experiments only.

Start with [the Windows guide](docs/RUN_MARVEL.md) and [the acceptance record](docs/ACCEPTANCE.md). The current local kit is `dist/MARVEL-Desktop.zip`. It includes the frozen RGB model, offline check, recorder, interval reviewer, scoring and replay comparison. The separate language model and private media stay on the development machine.

The launcher compares landmark geometry (EAR), a trained eye CNN and weighted fusion on each frame. Each method has a separate timer. EAR controls the default tone. Windows speech is optional. The camera monitor saves measurements and events locally. It does not record images.

**RGB update, 13 December 2026.** The new CNN caught 10 of 16 reviewed closed webcam pairs, up from zero. EAR caught 11 and fusion caught 12. None called any of the 98 reviewed open pairs closed. These frames come from one EAR calibration participant. Independent video event rates and physical Nano behavior remain unverified. Keep this model and kit local for noncommercial research.

![Three histories from the same recording](docs/assets/rgb_camera_timeline.svg)

## Set up another PC

Extract the local runtime ZIP and run `setup_marvel.cmd` with Python 3.11 x64 available. Then run `run_marvel.cmd`. The kit includes the selected ONNX graph, its metadata, the landmark model and checksum manifest. No GPU is required for the default application.

A Git checkout excludes model binaries and private data. After setup, `run_marvel.cmd --ear-only` runs the landmark baseline. For the complete comparison, restore the model files named in [the versioned profile](configs/phase1.json) from the local kit or train, export and build a new profile using the [reproduction guide](docs/RGB_GENERALIZATION.md).

## Read in this order

1. [Launch, adjust the camera, calibrate and troubleshoot](docs/RUN_MARVEL.md)
2. [Learn the pipeline with a timeline and code walkthrough](docs/learn/phase1.md)
3. [RGB decision record and reproduction commands](docs/RGB_GENERALIZATION.md) and [training walkthrough](docs/learn/rgb-generalization.md)
4. [Measurements, model hashes and evaluation results](docs/evidence/rgb_transfer.json)
5. [Original Jetson Nano transfer and acceptance procedure](docs/JETSON_SWITCH.md)
6. [Phase 1 proposal and acceptance criteria](docs/PHASE_1_SYSTEM_DESIGN.md)
7. [Independent interval review and scoring](docs/learn/event-review.md)
8. [Offline check, reports and replay timing](docs/learn/session-report.md)
9. [How the five fusion weights compared](docs/learn/fusion-validation.md)

## Earlier engineering records

These are dated experiments and component guides. Use the launcher above for the current application.

* [Camera collection and review](docs/CAMERA_EVALUATION_COLLECTION.md)
* [Original MRL profile and decisions](docs/PHASE1_DECISIONS.md)
* [Dataset inspection](docs/DATASET_ACCESS_AND_INSPECTION.md)
* [MRL training and known transfer failures](docs/MRL_LOCAL_CONTINUATION_2026_11_09.md)
* [RT BENE pilot](docs/RT_BENE_PUBLIC_DATA_EXPERIMENT_2026_11_10.md)
* [Comparison methodology](docs/FUSION_CALIBRATION_WORKFLOW.md)
* [Controller semantics](docs/TEMPORAL_CONTROLLER.md)
* [Perception subsystem](docs/PERCEPTION_INTEGRATION.md)
* [Team development workflow](docs/PERCEPTION_TEAM_WORKFLOW.md)
