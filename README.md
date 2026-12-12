# MARVEL eye closure monitor

Start with [the Windows guide](docs/RUN_MARVEL.md). On the prepared laptop double click `run_marvel.cmd`. Press Q or Escape to exit. Use this prototype for stationary experiments only.

The launcher compares landmark geometry (EAR), a trained eye CNN and weighted fusion on each frame. Each method has a separate timer. EAR controls the default tone. Windows speech is optional. The camera monitor saves measurements and events locally. It does not record images.

**Important limitation.** The selected CNN scored 93.53% on MRL validation and 72.47% on the held out MRL test. On 16 reviewed closed webcam pairs it detected zero. EAR and fusion each detected 11. Use CNN mode for comparison only. No independent video event rate or physical Nano run has been established.

![Three histories from the same recording](docs/assets/phase1_timeline.svg)

## Set up another PC

Extract the local runtime ZIP and run `setup_marvel.cmd` with Python 3.11 x64 available. Then run `run_marvel.cmd`. The kit includes the selected ONNX graph, its metadata, the landmark model and checksum manifest. No GPU is required for the default application.

A Git checkout excludes model binaries and private data. After setup, `run_marvel.cmd --ear-only` runs the landmark baseline. For the complete comparison, restore the model files named in [the versioned profile](configs/phase1.json) from the matching local kit or train, export and build a new profile using the [reproduction guide](docs/PHASE1_DECISIONS.md).

## Read in this order

1. [Launch, adjust the camera, calibrate and troubleshoot](docs/RUN_MARVEL.md)
2. [Learn the pipeline with a timeline and code walkthrough](docs/learn/phase1.md)
3. [Decision record, limitations and reproduction commands](docs/PHASE1_DECISIONS.md)
4. [Measurements, model hashes and evaluation results](docs/evidence/phase1.json)
5. [Original Jetson Nano transfer and acceptance procedure](docs/JETSON_SWITCH.md)
6. [Phase 1 proposal and acceptance criteria](docs/PHASE_1_SYSTEM_DESIGN.md)

## Earlier engineering records

These are dated experiments and component guides. Use the launcher above for the current application.

* [Camera collection and review](docs/CAMERA_EVALUATION_COLLECTION.md)
* [Dataset inspection](docs/DATASET_ACCESS_AND_INSPECTION.md)
* [MRL training and known transfer failures](docs/MRL_LOCAL_CONTINUATION_2026_11_09.md)
* [RT BENE pilot](docs/RT_BENE_PUBLIC_DATA_EXPERIMENT_2026_11_10.md)
* [Comparison methodology](docs/FUSION_CALIBRATION_WORKFLOW.md)
* [Controller semantics](docs/TEMPORAL_CONTROLLER.md)
* [Perception subsystem](docs/PERCEPTION_INTEGRATION.md)
* [Team development workflow](docs/PERCEPTION_TEAM_WORKFLOW.md)
