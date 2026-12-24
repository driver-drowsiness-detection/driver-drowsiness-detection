# From a recording to an event score

A single closed frame cannot tell you how long the eyes stayed shut. An **interval** is a period with a start, an end and a label. A **negative** interval includes normal blinking. A **closure event** is a visible sustained bilateral closure. **Unscorable** means the reviewer cannot justify either label. The application measures eye behavior during stationary experiments.

```mermaid
flowchart LR
    R[Original frames and times] --> V[Blind human review]
    R --> M[Three prediction histories]
    V --> L[Exported intervals]
    M --> P[Completed replay log]
    L --> B{Do source, images and policy match?}
    P --> B
    B -->|Yes| E[Count events and observed time]
    B -->|No| X[Reject comparison]
    E --> S[Pool distinct sessions within a partition]
```

## Run it on Windows

The example names below are placeholders for a new consenting participant, session and reviewer. Choose the participant partition before collecting results. Keep a person in one partition across every session. The existing camera participant belongs to calibration. Keep the reviewer away from predictions and from the prompt schedule. Use a fresh output directory under the ignored data tree. Run each step only after the previous one completes.

```powershell
$py = '.\.venv-cognition\Scripts\python.exe'
if (!(Test-Path $py)) { $py = '.\.venv-perception\Scripts\python.exe' }
$s = 'data/raw/camera/study01'
& $py scripts/record_camera_session.py $s --subject-id participant01 --seconds 60
& $py scripts/review_events.py "$s/frames.csv" "$s/events.json" --reviewer-id reviewer01 --split validation
.\run_marvel.cmd --frames "$s/frames.csv" --labels "$s/events.json" --silent --headless --output reports/local/study01.jsonl
```

Space explicitly starts the recorder. Q cancels preview or ends a capture. The normal live monitor saves no images. The recorder stores original full frames locally and may use hundreds of megabytes per minute. The final command produces a log, a summary JSON and a self contained HTML report.

### The boundary rule

The first unlabelled frame starts the current span. Play with P. Pause with P. Use Left and Right to move one image. Stop on the **first frame of the next span**. N, C or U assigns the preceding span. The last frame is included when finishing the recording. The source clock determines duration even if the preview is slow.

| Illustrative boundary | Key | What the reviewer has established |
| --- | --- | --- |
| First frame with both eyes closed at 2.5 s | N | Normal activity up to 2.5 s, including a short blink |
| First reopening at 5.0 s | C | One sustained closure from 2.5 to 5.0 s |
| Last sample at 6.0 s | N | Normal activity through the end |

The example presumes all boundaries were visible. If visibility fails, mark that period U instead. A closure shorter than 1.5 seconds belongs in negative time when its duration is clear. A gap greater than 0.25 seconds requires an unscorable span covering that gap. Do not award an event for an instruction to close.

Every marked span saves progress. Undo removes the most recent span. Replay span goes to its start. Close and restart the same command to resume. Export only after the entire clip is reviewed. For another independent review, give a different output filename and the actual reviewer ID.

## Code walkthrough

| Source | Reason and example |
| --- | --- |
| `scripts/review_events.py:12` | The preview shows the image, original time and prior label. It never opens the prediction log. |
| `src/marvel/event_review.py:13` | `validate_intervals` finds exact boundaries on the source clock. A 0.2 second event, an overlap or unexplained lost time fails validation. |
| `src/marvel/event_review.py:40` | `EventReview` binds the reviewer, subject, split, timing policy and media. Replacing a PNG while retaining its filename changes the image digest. |
| `src/marvel/event_review.py:72` and `:90` | Save progress through a temporary file. Recheck the input before export. A progress file cannot be scored as a completed review. |
| `scripts/evaluate_events.py:90` and `:14` | `score` checks identity before `evaluate` joins alerts to intervals. Only the first matching alert counts. A second one is a duplicate. A missed event remains a miss even with unknown predictions. |
| `scripts/evaluate_study.py:30` and `:11` | `study` rejects repeats and inconsistent settings. `pool` adds counts and durations before dividing. |

To combine two distinct reviewed sessions from the same partition, with the same prediction settings, use the following example after producing both logs.

```powershell
& $py scripts/evaluate_study.py reports/local/validation.json --split validation --pair reports/local/study01.jsonl data/raw/camera/study01/events.json --pair reports/local/study02.jsonl data/raw/camera/study02/events.json
```

The result contains pooled counts, one group per participant in first appearance order and log hashes. Protect it as private. Grouping relies on accurate anonymous IDs. The software cannot establish consent, true identity, independence of participants or genuine reviewer attention.

## Common mistakes

* **Averaging rates.** In an invented example, one false alert in 60 observed seconds and zero in another 540 seconds gives 1 × 3600 / 600 = 6 per observed hour. Averaging the two hourly rates gives an incorrect 30.
* **Counting unavailable time as normal.** Only adjacent known observations on the same track within the allowed gap contribute observed negative time. Missing exposure yields an unavailable rate.
* **Mixing labels and predictions.** The sparse eye review supports image metrics. The interval review supports event metrics. Neither the staged prompts nor the detector can label its own event evaluation.

## Three checks for understanding

1. In the example an alert arrives at 4.0 s. How long after closure onset is that?
2. In `validate_intervals`, which label can cover a missing half second?
3. In `pool`, why does a session with no negative exposure add no hours to the denominator?

Answers are 1.5 seconds, unscorable, and zero observed time respectively.
