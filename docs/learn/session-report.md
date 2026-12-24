# A reproducible demonstration without a camera

A **probe** exercises one component with known input. A **replay** feeds recorded observations through the real pipeline. A **report** explains what happened. Only a separate set of labels can establish whether the observations were correct.

```mermaid
flowchart TD
    A[Offline check] --> B[Verify assets and kit files]
    B --> C[Blank image through landmark detector]
    B --> D[Numeric ramp through RGB network]
    B --> E[Scripted eye evidence through three timers]
    C --> F[Check results]
    D --> F
    E --> F
    F --> G[Local HTML and summary JSON]
    H[Camera or original recorded images] --> I[Full perception and cognition]
    I --> J[Timestamped JSON log]
    J --> G
    K[Independent interval export] --> L[Optional scoring]
    J --> L
    L --> G
```

## Follow the code

1. `scripts/check_marvel.py:18` compares each listed file with its SHA256 digest in an extracted kit. In a checkout the profile still verifies assets. This detects accidental edits. A matching digest cannot prove who shipped the archive.
2. `scripts/check_marvel.py:34` exercises two real models. The blank frame should yield no face. A fixed tensor should yield a logit close to 5.34667349. A logit is the network output before conversion to a score.
3. `scripts/check_marvel.py:50` supplies artificial measurements to `Comparison.update`. A 200 ms blink and a wink give no alarm. A closure beginning at 3.0 s should alert at 4.5 s. Reopening at 5.5 s permits recovery at 6.0 s. Missing observations from 7.0 s produce an unavailable event at 9.0 s.
4. `scripts/monitor.py:96` starts report generation only after the run finishes. `scripts/profile_runtime.py:18` checks the run and frame counts. A camera stall adds an unknown observation and no captured frame.
5. `scripts/session_report.py:24` builds a table and embeds the SVG. Line 119 writes separate HTML and JSON files. The page omits images and source paths. The original log still contains paths and measurements.
6. `scripts/compare_replays.py:11` checks the source bytes and prediction settings. Line 58 compares every source timestamp, observation, state, active alarm and event kind. This is a behavioral comparison. A raw score may differ without changing a decision.

## Why decode ahead

Decoding a saved image and classifying its eyes use different resources. Running those steps sequentially leaves the classifier waiting for every image. **Prefetching** means preparing the next image early. A single waiting frame limits memory while retaining the complete recording.

```mermaid
sequenceDiagram
    participant D as Decoder
    participant C as Replay clock
    participant M as Monitor
    D->>C: Frame 1 and its digest
    C->>D: Start frame 2
    C->>M: Process frame 1 at recorded time
    D->>C: Frame 2 ready
    M->>C: Decision 1 saved
    C->>D: Start frame 3
    C->>M: Process frame 2 at recorded time
```

`src/marvel/perception/recording.py:10` checks frame order and time. Line 38 decodes precisely the bytes it fingerprints. Line 52 submits one future at a time and adds an image fingerprint only when the caller consumes that frame. The generator closes its worker even on early exit. Live capture keeps its existing latest frame policy.

| Measurement | Example interpretation |
| --- | --- |
| Sample span | Last source timestamp minus first source timestamp |
| Processing p95 | 95 percent of measured frames finished perception through decision within this duration |
| Scheduling lag | Elapsed replay wall time minus elapsed media time. A rising value means playback is falling behind |
| Known samples | Both eyes agreed. The share can differ from time coverage on irregular video |
| Time coverage | Observed time on valid adjacent samples divided by the clip duration |
| Alarm delay | Source timestamp of the alert minus reviewed onset. Speaker latency is separate |

## Common mistakes

* Never use the offline timer scenario as model accuracy evidence. Its eye inputs are scripted.
* A low processing time can coexist with high scheduling lag. Inspect both.
* A completed playback call does not confirm sound reached a listener. A clip that ends in an active alarm has no confirmed recovery.

## Three checks for understanding

1. In the scripted scenario, why is there one alert instead of an alert on every closed frame?
2. If the monitor stops while a frame is decoding, should that next frame enter the run digest?
3. If a replay has 100% known samples but no labels, can its recall be calculated?

The controller latches the episode until recovery. Only delivered frames enter the digest. Recall requires independently known positives.
