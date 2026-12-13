# From an eye crop to a single warning

The monitor answers three different questions. It estimates each eye, decides whether both eyes agree, then checks how long the agreement lasts. A perfect classifier on individual images could still trigger too often if the clock or recovery logic were wrong.

![Recorded decision timeline](../assets/rgb_camera_timeline.svg)

The chart shows actual decisions from a recorded calibration session. Gray sections are unknown observations. Orange sections show bilateral closure. The red line marks a confirmed event. Nothing on this chart supplies the true eye labels.

## Read the code in execution order

```mermaid
flowchart TD
    A[Camera or timed recording] --> B[Find exactly one face and check both eyes]
    B --> C[EAR from six landmarks]
    B --> D[CNN from a normalized RGB crop]
    C --> E[Map EAR to a closure score]
    D --> F[Weighted fusion]
    E --> F
    C --> G[EAR history]
    D --> H[CNN history]
    F --> I[Fusion history]
    G --> J[Selected event source]
    H --> J
    I --> J
    J --> K[Immediate tone]
    J --> L[Optional background speech]
    G --> M[Timeline and log]
    H --> M
    I --> M
```

| Step | Meaning and reason | Code and example |
| --- | --- | --- |
| 1. Bind the inputs | A digest identifies the exact bytes used. A mismatched model can invalidate a comparison. | `scripts/monitor.py` lines 17 to 30 checks the asset hashes before starting capture. |
| 2. Preserve time | Media time is when the observation occurred. Processing time is how long the computer took. | `src/marvel/perception/recording.py` line 8 streams one PNG at a time. A 130 ms recorded gap stays 130 ms even on a faster computer. |
| 3. Measure | Eye aspect ratio divides average eyelid separation by eye width. Pixel coordinates avoid distorting this ratio. | `src/marvel/perception/detection.py` line 68 locates the eyes. `src/marvel/cognition/ear_classifier.py` line 29 measures them. A hypothetical 6 pixel average gap over 30 pixels yields 0.20. |
| 4. Learn | A convolutional neural network learns image features from examples labelled open or closed. The output logit is a signed score. | `scripts/train_rgb.py` line 74 trains on balanced batches and saves the model with the lowest validation loss. `src/marvel/cognition/cnn_architecture.py` line 41 produces one logit per eye. See [the RGB walkthrough](rgb-generalization.md). |
| 5. Combine | A decreasing logistic curve converts EAR into a closure score. Matching the sample, time, track and side prevents mixing different eyes. | `src/marvel/cognition/camera_pipeline.py` line 54 checks identity. In a hypothetical example, 0.75 × 0.8 plus 0.25 × 0.4 gives 0.7. A missing input yields UNKNOWN. |
| 6. Confirm | A timer requires continuous sampled evidence. An episode identifies the interval between an alarm and recovery. | `src/marvel/cognition/trigger.py` lines 69 to 125 update the timer. Line 111 checks that no episode is already active. |
| 7. Act | A worker handles sound in the background so frame processing can continue. | `src/marvel/actuation/audio.py` lines 15 to 51 select the player and bound submissions. Repeated events cannot build up a sound queue. |
| 8. Evaluate | Coverage measures how often a decision exists. Recall measures the fraction of positives recovered. | `scripts/compare_faces.py` lines 21 to 48 retain abstentions. `scripts/evaluate_events.py` lines 13 to 77 count each true interval at most once. |

## Follow the scripted timing test

```mermaid
sequenceDiagram
    participant Eye as Both eyes
    participant Clock as Closure controller
    participant Sound as Tone worker
    Eye->>Clock: Closed at 1.0 s
    Eye->>Clock: Open at 1.2 s
    Note over Clock: Blink cancels the timer
    Eye->>Clock: Closed from 2.5 s
    Eye->>Clock: Still closed at 4.0 s
    Clock->>Sound: One prolonged closure
    Eye->>Clock: Open from 5.0 s
    Eye->>Clock: Still open at 5.5 s
    Note over Clock: Episode recovered
```

These are programmed times in a six second test. Two reviewed images stand in for a sequence. The monitor sees only pixels and timestamps. The evaluator sees the expected intervals afterwards. Run the exercise in the full checkout using the commands in [the decision record](../PHASE1_DECISIONS.md).

## Mistakes worth catching

* A blink, wink and head turn can produce different missing evidence. A wink is UNKNOWN when the two eyes disagree. A head turn can remain valid if both eyes are usable. Talking changes MAR and should never trigger a warning alone.
* A one second capture gap breaks pending closure. Losing a face during an active alarm cannot prove recovery.
* Open eyes mistakenly classified closed are false positives. A false alarm additionally requires sustained evidence. The denominators differ.
* Adjacent frames from the same person cannot substitute for an independent test participant. Never tune a threshold on the held out test results.

## Three checks for recall

1. In `src/marvel/cognition/trigger.py` line 111, a pending closure must reach 1.5 seconds. A hypothetical 400 ms gap exceeds the allowed 250 ms. Counting that gap would invent evidence. **When does confirmation restart?** At the next valid closed observation.
2. In `scripts/compare_faces.py` line 21, the report separates unknown predictions. Suppose a classifier detects 8 of 10 closed faces and abstains on two. Dropping those two hides its failure to decide. **What is recall including abstentions?** Eight divided by ten, or 80%.
3. In `scripts/jetson_check.py` line 32, a synthetic tensor produces one expected logit. The test bypasses camera capture and landmarks. A successful result proves only that part of the graph path. **What must still run?** Capture, landmarks, preprocessing, all three histories, audible output and evaluation on target recordings.
