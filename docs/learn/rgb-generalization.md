# Why the webcam CNN failed and how to test the fix

A classifier can learn the look of a camera along with the shape of an eyelid. A change in what the model sees at deployment is called **domain shift**. It matters when the same closed eye gets a very different score under new lighting or optics. In [the measurements](../RGB_GENERALIZATION.md), taking 30% off the pixel values changed 55 decisions for the old model and two for the new one.

```mermaid
flowchart TD
    A[CEW faces] --> B[Same face detector and eye crop as laptop]
    C[RT BENE pairs] --> D[Keep entire people together]
    B --> E[Keep related face groups together]
    D --> F[Separate training, validation and test]
    E --> F
    F --> G[Training only. Balance classes and sources, then augment]
    G --> H[Normalize each channel and train the CNN]
    H --> I[Validation selects epoch 23]
    I --> J[Freeze checkpoint and export ONNX]
    J --> K[Compare PyTorch and OpenCV]
    K --> L[Run frozen model on test data and webcam]
    M[Reviewed webcam labels] --> N[Score decisions]
    L --> N
```

## Follow an eye through the code

| Concept | Purpose | Code to inspect | Example |
| --- | --- | --- | --- |
| Partitioning | Keep related examples out of other splits to limit leakage. | `scripts/prepare_rgb.py` lines 28, 64 and 118 group faces, separate participants and check pixels. | Both eyes of participant 005 stay in test, across all timestamps. |
| Weak supervision | Let a shared label teach a useful pattern while acknowledging ambiguity. | `scripts/train_rgb.py` line 17 loads a pair and repeats its label. | A blink pair generates two training targets even though the two eyelids may differ. |
| Stratified sampling | Give the rare blink class a useful gradient. | `scripts/train_rgb.py` line 74 builds sampling pools and draws four equal groups. | A 128 eye batch has 32 CEW open, 32 CEW closed, 32 RT open and 32 RT closed. |
| Augmentation | Teach tolerance to small camera changes without modifying evaluation images. | `scripts/train_rgb.py` line 33 builds an affine grid, resamples pixels and adds blur or noise. | A slightly shifted lid still has the same target. |
| Standardization | Measure relative brightness within each crop. | `src/marvel/training/transforms.py` lines 25 and 31 and `scripts/train_rgb.py` line 52 implement matching NumPy and PyTorch paths. | A pixel of 92 in a channel with mean 80 and deviation 6 becomes (92 minus 80) / max(6, 12) = 1. |
| Spatial pooling | Keep an approximate location for each feature. | `src/marvel/cognition/cnn_architecture.py` lines 22 to 42 create six convolutions, three max pools and a final average pool. | Height by width goes from 32 by 64 to 16 by 32, 8 by 16, 4 by 8 and 2 by 4. The last layer receives 48 × 2 × 4 = 384 values. |
| Loss and selection | Penalize confident mistakes, then choose the best validation epoch. | `scripts/train_rgb.py` lines 62 and 74 calculate class balanced validation loss and save improving checkpoints. | Epoch 23 had lower validation loss than epoch 24. Both were trained without webcam labels. |
| Inference | Apply the transform attached to the graph and calculate a score. | `src/marvel/cognition/cnn_inference.py` lines 85 to 107 check the file identities and select the preprocessing. | Logit zero becomes 0.5 after sigmoid. Both eyes must agree for a known bilateral state. |
| Ranking | Check whether closed eyes get higher scores than open eyes across all cutoffs. | `scripts/diagnose_transfer.py` line 20 sorts open scores, counts lower scores for each positive and gives ties half credit. | AUC 0.924 means approximately 92.4% of the possible closed versus open comparisons are ordered correctly with that tie rule. It is a ranking measure. |
| Coverage | Count how often the system was able to decide. | `scripts/compare_faces.py` lines 21 and 34 preserve unknowns and also report the common subset. | RGB CNN decided 106 of 114 pairs. Its 10 detected closures count against all 16 positives, including 3 unknowns. |

## Common mistakes

* Treating a score of 0.9 as a calibrated 90% chance. Balanced sampling changes the training prevalence. Calibration needs separate data.
* Lowering the cutoff after looking at the test person. This reuses the answer key and still cannot reorder the scores.
* Confusing eye decisions, matching pairs and time intervals. A long closure may yield many closed pairs but only one alert.
* Treating a successful graph check on Windows as proof of performance on a NoIR sensor. The graph test bypasses the camera.

## Three worked checks

1. `scripts/diagnose_transfer.py` line 20 compares rankings. The old model ranked typical closed eyes below open eyes. A monotonic calibration preserves order. **Could temperature scaling repair this ranking?** No. Every pair retains its original order.
2. `scripts/compare_faces.py` line 21 counts three CNN false negatives and three closed abstentions. Ignoring abstentions discards difficult samples. **Which recall measures recovery of all reviewed positives?** 10 / 16 = 62.5%. The conditional figure 10 / 13 = 76.9% answers a different question.
3. `scripts/prepare_rgb.py` line 64 reads consecutive eye pairs. Nearby frames share a person and scene. A random frame split can put near copies on both sides. **What split tests transfer to a new RT participant?** Reserve every frame from that participant for one partition before training.

## Interview angle

Describe how you separated a ranking failure from a cutoff problem. Explain the matched grayscale control, evaluation on unseen participants and the gap between a blink label and a sustained closure alert.

## Notes

* Balance the training batches and preserve the evaluation distribution.
* Keep related eyes and frames together.
* Select checkpoints on validation data.
* Report abstentions and false positives alongside recall.
* Test real event timing with independently annotated recordings.
