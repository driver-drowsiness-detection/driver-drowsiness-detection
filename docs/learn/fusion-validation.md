# Choosing how much weight to give the CNN

**Fusion** combines two measurements of the same eye. The raw eyelid ratio decreases as the eye closes. The CNN score increases. A decreasing logistic mapping puts them in the same direction. The coefficient alpha controls how much influence the CNN has.

```mermaid
flowchart LR
    A[Six eyelid points] --> B[EAR]
    B --> C[Map to closure score]
    D[RGB crop] --> E[CNN score]
    C --> F[Weighted average per eye]
    E --> F
    F --> G[Threshold both eyes at 0.5]
    G --> H{Both valid and in agreement?}
    H -->|Yes| I[Open or closed]
    H -->|No| J[Unknown]
    I --> K[Count against source class]
    J --> K
```

For an illustrative eye with mapped EAR 0.8 and CNN 0.2, a 25% CNN weight gives 0.65. Increasing the weight to 75% gives 0.35. One eye can therefore cross the decision boundary even when both input models stay unchanged.

## Validation measurement

The [reproducible result](../evidence/cew_validation_weights.json) covers the CEW validation groups for the existing RGB profile. All 193 closed and 180 open face classes remain in the denominator, including failed crops. The comparison uses the mean of the correct fraction in each class, counting unknown as incorrect. Giving each class equal weight prevents a larger class from dominating.

| CNN weight | Closed detected | Open correct | Open called closed | Unknown pairs | Balanced correct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 181 | 114 | 43 | 35 | 78.56% |
| 25% | 181 | 125 | 39 | 28 | 81.61% |
| 50% | 181 | 155 | 12 | 25 | 89.95% |
| 75% | 176 | 169 | 3 | 23 | 92.54% |
| 100% | 173 | 169 | 3 | 26 | 91.76% |

At 75%, the calculation is (176 / 193 + 169 / 180) / 2. The best measured weight on this objective is a candidate for a separate camera study. The frozen runtime still uses 25%. Choosing a different method for sound requires evidence about missed events, false alerts, timing and visibility on the target camera.

## Reproduce in the source checkout

```powershell
.\.venv-cognition\Scripts\python.exe scripts/compare_faces.py --cew data/raw/cew/normalized/dataset_B_FacialImages --split validation --weights reports/local/weights01.json
```

1. `scripts/compare_faces.py:160` refuses the weight comparison on a test split. The command needs the authorized CEW release and the full source checkout.
2. `scripts/compare_faces.py:84` uses the original split function and runs the actual landmark and RGB models once per face.
3. `scripts/compare_faces.py:50` reconstructs each eye estimate, maps geometry, and applies five CNN weights to the same measurements. The runtime fusion function is used for each valid eye.
4. `scripts/compare_faces.py:21` counts errors and unknowns separately. The weight study computes a balanced score from those counts, then returns the highest scoring candidate without editing the configuration.

## Common mistakes

* An open face called closed in a photo is one classification error. There is no elapsed time to infer an alarm.
* Both fusion endpoints still require both branches. Their coverage can differ from a standalone estimator.
* The same validation source helped select the CNN epoch. Face classes are weak labels and identity overlap remains unresolved. Do not promote this result to independent test accuracy.

## Three checks for understanding

1. In the illustrative example, which score wins at alpha 0.75?
2. In the table, how many fewer open photos became false closures at 75% compared with 25%?
3. Why does the total include a face for which no valid crop exists?

The CNN has the larger weight, 36 fewer open photos were misclassified, and crop failure is part of the complete system’s performance.
