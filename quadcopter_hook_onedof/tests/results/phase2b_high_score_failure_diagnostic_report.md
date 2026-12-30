# Phase 2B zero-cost high-score failure diagnostic

## Question

Why do states assigned a high 4D capture score still fail, and do the 17 pure-success nominal conditions identify a stable favorable region? No new simulation was run for this analysis.

## Group-held-out feature comparison

All results use the same five-fold nominal-group-held-out splits repeated five times. The top-tail metrics are computed only inside each held-out fold.

| Descriptor | ROC AUC | Brier | Top-10% capture rate | Top-20% capture rate |
|---|---:|---:|---:|---:|
| 4D | 0.807 +/- 0.080 | 0.173 +/- 0.042 | 0.649 +/- 0.280 | 0.649 +/- 0.182 |
| 4D+dbeta | 0.824 +/- 0.074 | 0.163 +/- 0.037 | 0.727 +/- 0.220 | 0.684 +/- 0.178 |
| 4D+accel | 0.846 +/- 0.066 | 0.153 +/- 0.034 | 0.802 +/- 0.177 | 0.748 +/- 0.153 |
| 4D+dbeta+accel | 0.846 +/- 0.065 | 0.154 +/- 0.032 | 0.838 +/- 0.163 | 0.734 +/- 0.153 |

### Paired change relative to 4D

| Descriptor | Delta AUC (wins/25) | Delta top-10% (wins/25) | Delta top-20% (wins/25) |
|---|---:|---:|---:|
| 4D+dbeta | +0.017 (21/25) | +0.078 (16/25) | +0.036 (16/25) |
| 4D+accel | +0.039 (22/25) | +0.153 (19/25) | +0.099 (21/25) |
| 4D+dbeta+accel | +0.039 (20/25) | +0.189 (20/25) | +0.086 (20/25) |

### Global repeated-OOF ranking

| Descriptor | Ranking unit | Tail | Selected | Capture rate | 95% Wilson CI |
|---|---|---:|---:|---:|---:|
| 4D | trial | 10% | 90 | 0.700 | [0.599, 0.785] |
| 4D | trial | 20% | 180 | 0.656 | [0.584, 0.721] |
| 4D | nominal | 10% | 9 | 0.656 | [0.553, 0.746] |
| 4D | nominal | 20% | 18 | 0.683 | [0.612, 0.747] |
| 4D+dbeta | trial | 10% | 90 | 0.800 | [0.706, 0.870] |
| 4D+dbeta | trial | 20% | 180 | 0.717 | [0.647, 0.777] |
| 4D+dbeta | nominal | 10% | 9 | 0.767 | [0.669, 0.842] |
| 4D+dbeta | nominal | 20% | 18 | 0.694 | [0.624, 0.757] |
| 4D+accel | trial | 10% | 90 | 0.789 | [0.694, 0.860] |
| 4D+accel | trial | 20% | 180 | 0.806 | [0.742, 0.857] |
| 4D+accel | nominal | 10% | 9 | 0.767 | [0.669, 0.842] |
| 4D+accel | nominal | 20% | 18 | 0.844 | [0.784, 0.890] |
| 4D+dbeta+accel | trial | 10% | 90 | 0.800 | [0.706, 0.870] |
| 4D+dbeta+accel | trial | 20% | 180 | 0.778 | [0.712, 0.832] |
| 4D+dbeta+accel | nominal | 10% | 9 | 0.767 | [0.669, 0.842] |
| 4D+dbeta+accel | nominal | 20% | 18 | 0.844 | [0.784, 0.890] |

## High-score false positives

The largest 4D false-positive concentration is nominal 87 (pure_failure, observed capture rate 0.0), contributing 10 failed top-10% trials and 10 failed top-20% trials.

Nominal 87 remains in the global top 10% under every descriptor: 4D selects 10/10 failures, 4D+dbeta selects 10/10 failures, 4D+accel selects 10/10 failures, 4D+dbeta+accel selects 10/10 failures.

### Nominal 87 local comparison

| Nominal | Relationship | Capture rate | 4D distance | 4D score | +accel score | Lock entry | Entered then escaped |
|---:|---|---:|---:|---:|---:|---:|---:|
| 87 | high_score_failure | 0.000 | 0.000 | 0.883 | 0.820 | 1.000 | 1.000 |
| 85 | nearest_pure_success | 1.000 | 0.927 | 0.552 | 0.633 | 1.000 | 0.000 |
| 35 | nearest_mixed | 0.100 | 0.786 | 0.128 | 0.184 | 1.000 | 0.900 |
| 59 | nearest_pure_failure | 0.000 | 0.785 | 0.129 | 0.141 | 1.000 | 1.000 |

Nominal 87 enters the geometric lock region in 100% of trials but escapes after entry in 100%. Its mean contact occupancy is 0.083. This dominant false positive is a retention failure after successful entry, not a no-contact or simple geometric miss.

## Within-nominal perturbation discrimination

The following AUC is computed separately inside each of the 29 mixed nominal conditions and then averaged. It tests success-versus-failure ranking while the nominal command is fixed.

| Descriptor | Mean AUC | Median AUC | Delta vs. 4D | Wins / ties / losses |
|---|---:|---:|---:|---:|
| 4D | 0.479 | 0.438 | +0.000 | 0 / 29 / 0 |
| 4D+dbeta | 0.516 | 0.444 | +0.037 | 10 / 8 / 11 |
| 4D+accel | 0.543 | 0.562 | +0.064 | 12 / 6 / 11 |
| 4D+dbeta+accel | 0.572 | 0.688 | +0.092 | 13 / 7 / 9 |

## Pure-success nominal conditions

- Count: 17 (0 low, 3 boundary, 14 high design strata).
- Their 4D OOF nominal scores range from 0.206 to 0.859, with median 0.561.
- Each condition has 10/10 observed captures, but its individual 95% Wilson interval is only [0.722, 1.000].

### 4D neighborhood concentration

| Metric | Observed | Random-subset mean | Permutation p |
|---|---:|---:|---:|
| mean_nearest_pure_success_distance_4d_z | 1.011 | 1.223 | 0.0507 |
| pure_success_fraction_among_1nn | 0.235 | 0.179 | 0.3728 |
| pure_success_fraction_among_3nn | 0.314 | 0.179 | 0.0372 |
| pure_success_fraction_among_5nn | 0.365 | 0.179 | 0.0019 |

Nearest 4D neighbors of the 17 pure-success conditions are: 4 pure-success, 8 mixed, and 5 pure-failure.

### Nearest contrasting conditions

- Median standardized 4D distance to nearest mixed condition: 0.864.
- Median standardized 4D distance to nearest pure-failure condition: 0.919.
- Median standardized |Delta dbeta| for nearest mixed/pure-failure pairs: 0.343 / 0.343.
- Median standardized acceleration distance for nearest mixed/pure-failure pairs: 0.211 / 0.220.

## Interpretation

Actual section acceleration is a reproducible missing-state signal in this dataset: 4D+accel raises mean held-out top-10% precision by 0.153 and top-20% precision by 0.099. The top-20% gain occurs in 21/25 paired folds.

Adding rod angular rate on top of acceleration changes AUC by +0.000, top-10% precision by +0.036, and top-20% precision by -0.013. This does not support retaining dot beta after acceleration.

Acceleration explains many, but not all, high-score failures. The dominant nominal 87 remains highly ranked even in the expanded models, while all ten trials enter and then leave the lock region. A high RF score therefore fails for two related reasons: 4D omits useful instantaneous dynamics, and sparse nonlinear sampling smooths over local retention-failure islands. This is local overlap and post-entry sensitivity, not merely a global calibration offset.

Even the strongest expanded descriptor has mean within-mixed-nominal AUC 0.572. Most of its benefit is therefore between nominal operating conditions; it still weakly predicts which perturbation succeeds within a fixed mixed condition.

The current Phase 2B checkpoint stores section snapshots, commands, perturbations, and outcomes but not full pre-contact state histories. Consequently this analysis cannot rule out unrecorded path dependence or sensitivity accumulated between the section, first contact, and final retention.

The actual acceleration is an unsmoothed finite-difference quantity at the section and spans a wide range in this dataset. Its predictive gain is group-held-out, but its numerical robustness and experimental observability must be checked before promoting the provisional 6D score to a final descriptor.

## Decision

Retain 4D as the compact geometric/configuration descriptor used for interpretation, but do not freeze it as the final reliability-model input. For the next acquisition study, use 4D+(a_n,a_t) as a provisional six-dimensional score because its top-tail gain transfers across held-out nominal groups. Keep dot beta diagnostic-only. The score is still not a probability and must not enter the planner as a reliability constraint. Targeted discovery must explicitly sample around nominal 87-like retention failures and the pure-success neighborhoods before a locked confirmation experiment.
