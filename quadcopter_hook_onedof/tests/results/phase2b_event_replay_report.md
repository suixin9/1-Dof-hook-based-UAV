# Phase 2B event-instrumentation replay

## Data integrity and event decomposition

- Replayed trials: **900**; capture-model rows: **900**; engaged retention rows: **857**.
- Outcomes: **N=43**, **E=555**, **S=302**. Engagement rate is **95.2%**; sustained-capture rate is **33.6%**; retention conditional on engagement is **35.2%**.
- Replay checks (outcome/mode/lock/event interpolation): **900/900/900/900** of 900; maximum legacy Sigma10 delta: **0.00e+00**.
- Lock entry occurs a median **292.8 ms** after first contact. Active contact is present at the entry sample in **49/857** engaged trials; the median associated-contact offset is **-91.1 ms**.
- Predictors were restricted to instantaneous section or entry states. No force peak, final contact ratio, hold duration, terminal angle, or other future quantity was used.

## Pre-contact section coverage

| Section | Before first contact | Median lead time (ms) | Minimum lead time (ms) |
|---|---:|---:|---:|
| Sigma10 | 900/900 | 38.48 | 17.29 |
| Sigma20 | 900/900 | 23.10 | 8.06 |
| Sigma25 | 900/900 | 15.58 | 3.11 |

## Core 4D comparison

Grouped validation uses 5 x 5 repeated StratifiedGroupKFold with each nominal condition kept wholly in train or test. The retention comparison uses the same engaged trials and identical folds for all section and entry models.

| Task | State | AUC | Brier | Top-20 retained | Mean within-mixed AUC |
|---|---|---:|---:|---:|---:|
| capture_all | Sigma10 4D | 0.816 +/- 0.069 | 0.171 +/- 0.034 | 0.649 +/- 0.156 | 0.503 (29 nominals) |
| capture_all | Sigma20 4D | 0.738 +/- 0.087 | 0.195 +/- 0.035 | 0.467 +/- 0.171 | 0.578 (29 nominals) |
| capture_all | Sigma25 4D | 0.753 +/- 0.083 | 0.191 +/- 0.034 | 0.504 +/- 0.184 | 0.531 (29 nominals) |
| retention | Sigma10 4D | 0.807 +/- 0.071 | 0.175 +/- 0.037 | 0.666 +/- 0.216 | 0.406 (27 nominals) |
| retention | Sigma20 4D | 0.761 +/- 0.073 | 0.194 +/- 0.031 | 0.512 +/- 0.215 | 0.566 (27 nominals) |
| retention | Sigma25 4D | 0.775 +/- 0.073 | 0.187 +/- 0.032 | 0.574 +/- 0.202 | 0.526 (27 nominals) |
| retention | Entry 4D | 0.841 +/- 0.079 | 0.157 +/- 0.047 | 0.666 +/- 0.199 | 0.714 (27 nominals) |

## Diagnostic variables at each section

| State | AUC | Delta from section 4D | Top-20 retained |
|---|---:|---:|---:|
| Sigma10 4D | 0.807 +/- 0.071 | +0.000 | 0.666 +/- 0.216 |
| Sigma10 4D+dbeta | 0.824 +/- 0.064 | +0.017 | 0.689 +/- 0.196 |
| Sigma10 4D+accel | 0.846 +/- 0.063 | +0.039 | 0.742 +/- 0.198 |
| Sigma10 7D | 0.845 +/- 0.060 | +0.038 | 0.749 +/- 0.199 |
| Sigma20 4D | 0.761 +/- 0.073 | +0.000 | 0.512 +/- 0.215 |
| Sigma20 4D+dbeta | 0.779 +/- 0.064 | +0.019 | 0.586 +/- 0.198 |
| Sigma20 4D+accel | 0.838 +/- 0.054 | +0.077 | 0.715 +/- 0.162 |
| Sigma20 7D | 0.846 +/- 0.050 | +0.085 | 0.735 +/- 0.152 |
| Sigma25 4D | 0.775 +/- 0.073 | +0.000 | 0.574 +/- 0.202 |
| Sigma25 4D+dbeta | 0.797 +/- 0.071 | +0.023 | 0.613 +/- 0.214 |
| Sigma25 4D+accel | 0.875 +/- 0.048 | +0.101 | 0.761 +/- 0.150 |
| Sigma25 7D | 0.872 +/- 0.046 | +0.097 | 0.749 +/- 0.146 |

## Nominal 87 sanity check

Nominal 87 has 10/10 engagement and 10/10 escape, so a useful retention model should place it on the low-score side.

| State | Mean retention score | High-score rank | Percentile |
|---|---:|---:|---:|
| Sigma10 4D | 0.871 | 6/88 | 94.3% |
| Sigma20 4D | 0.500 | 30/88 | 67.0% |
| Sigma25 4D | 0.522 | 28/88 | 69.3% |
| Entry 4D | 0.345 | 46/88 | 48.9% |

## Frozen decision

**Decision: branch C.** Under the thresholds fixed before analysis, neither a compact pre-contact state nor the entry state passes all predictiveness and nominal-87 sanity thresholds. 
The best near-contact primary state is Sigma25 4D (AUC 0.775, mixed-nominal AUC 0.526); Entry 4D gives AUC 0.841 and mixed-nominal AUC 0.714. The entry AUC difference is +0.066, and nominal 87 is at the 48.9th score percentile.

This conservative branch-C acceptance result should not hide the useful structural signal: Entry 4D clearly improves both aggregate and within-mixed discrimination over the primary near-contact 4D states, and it moves nominal 87 from rank 6/88 at Sigma10 to 46/88. However, nominal 87 remains near the score median rather than clearly on the low-retention side. The defensible architecture is therefore a B-style short rigid-hook rollout followed by an empirical retention score, but the score should be used only for C-style soft ranking, not as a deterministic feasibility constraint.

The acceleration diagnostic also rejects the hypothesis that Sigma10 was merely too far from contact: adding (an, at) changes AUC by +0.039 at Sigma10, +0.077 at Sigma20, and +0.101 at Sigma25. Sigma25 4D+accel reaches AUC 0.875, but nominal 87 still lies at a score percentile of 69.3%. Higher aggregate AUC therefore does not repair the known false-confidence case.

Decision thresholds: branch A requires near-contact AUC >= 0.70, mixed-nominal AUC >= 0.60, and entry gain <= 0.03; branch B requires entry AUC >= 0.70, mixed-nominal AUC >= 0.60, entry gain > 0.03, and nominal-87 percentile <= 35%. All other results select branch C.

## Paper-facing interpretation

- Geometric engagement is necessary but not sufficient for sustained passive capture.
- Freeze the state search here. Use an entry-state retention score only as a soft trajectory-ranking term after a short rigid-hook rollout; do not claim a deterministic capture region or impose the score as a hard planner constraint.
- For the pre-contact dynamics claim, use: *A taut-cable surrogate is used for pre-contact trajectory reconstruction when the rigid hook remains in the tensile regime, and its consistency is verified against the rigid-hook dynamics.* Do not upgrade this to strict dynamic equivalence without a derivation.

Figures: `phase2b_event_replay_model_comparison.pdf` and `phase2b_event_replay_nominal87.pdf`.
