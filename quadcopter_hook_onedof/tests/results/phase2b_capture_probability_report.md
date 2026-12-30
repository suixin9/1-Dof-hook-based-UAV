# Phase 2B: Independent 4D Capture-Probability Study

## Frozen descriptor

The main capture descriptor is $[\Delta p_{z,\Sigma}, v_{n,\Sigma}, v_{t,\Sigma}, \beta_\Sigma]^\top$. The rod angular rate $\dot\beta_\Sigma$ remains a logged diagnostic and is not used by the model.

## Dataset integrity

- 900 independent perturbation trials at 90 new nominal conditions (10 repeats each).
- 302 sustained captures and 598 failures.
- Nominal outcomes: 44 pure-failure, 29 mixed, and 17 pure-success conditions.
- Every retained trial reached the pre-contact section before contact.
- Realized 4D ranges:
  - $\Delta p_{z,\Sigma}$ (m): [-0.088272, -0.057518]
  - $v_{n,\Sigma}$ (m/s): [0.480310, 1.155072]
  - $v_{t,\Sigma}$ (m/s): [-0.549981, 1.024509]
  - $\beta_\Sigma$ (rad): [-0.037603, 0.040766]

## Independent stratum transfer

| Design stratum | Captures / trials | Capture rate | 95% Wilson CI |
|---|---:|---:|---:|
| low | 17 / 300 | 0.057 | [0.036, 0.089] |
| boundary | 84 / 300 | 0.280 | [0.232, 0.333] |
| high | 201 / 300 | 0.670 | [0.615, 0.721] |

The old selector transfers as a ranking signal, but its nominal probabilities do not transfer as calibrated probabilities.

## Trial-level group-held-out validation

Five-fold validation is repeated five times, with all repeats from a nominal condition kept in the same fold.

| Model | ROC AUC | Brier | ECE | Balanced accuracy |
|---|---:|---:|---:|---:|
| raw_random_forest | 0.813 +/- 0.078 | 0.171 +/- 0.042 | 0.137 +/- 0.035 | 0.697 +/- 0.084 |
| sigmoid_calibrated_forest | 0.814 +/- 0.077 | 0.174 +/- 0.036 | 0.150 +/- 0.044 | 0.669 +/- 0.107 |
| isotonic_calibrated_forest | 0.809 +/- 0.075 | 0.173 +/- 0.038 | 0.125 +/- 0.048 | 0.693 +/- 0.095 |

### Trial-level threshold check

| Model | rho | Selected | Coverage | Capture rate | 95% Wilson CI | Conservative target met |
|---|---:|---:|---:|---:|---:|---:|
| raw_random_forest | 0.7 | 127 | 0.141 | 0.685 | [0.600, 0.759] | False |
| raw_random_forest | 0.8 | 52 | 0.058 | 0.692 | [0.557, 0.801] | False |
| raw_random_forest | 0.9 | 3 | 0.003 | 0.667 | [0.208, 0.939] | False |
| sigmoid_calibrated_forest | 0.7 | 41 | 0.046 | 0.610 | [0.457, 0.743] | False |
| sigmoid_calibrated_forest | 0.8 | 7 | 0.008 | 0.000 | [0.000, 0.354] | False |
| sigmoid_calibrated_forest | 0.9 | 0 | 0.000 | -- | [--, --] | False |
| isotonic_calibrated_forest | 0.7 | 41 | 0.046 | 0.610 | [0.457, 0.743] | False |
| isotonic_calibrated_forest | 0.8 | 11 | 0.012 | 0.000 | [0.000, 0.259] | False |
| isotonic_calibrated_forest | 0.9 | 1 | 0.001 | 0.000 | [0.000, 0.793] | False |

## Nominal-condition probability check

A second model regresses the observed capture fraction of each nominal condition from its mean realized 4D state. This directly checks whether ten-repeat success probabilities generalize to unseen nominal conditions.

- Nominal-rate RMSE: 0.351 +/- 0.046
- Trial-expanded ROC AUC: 0.796 +/- 0.068
- Trial-expanded Brier score: 0.176 +/- 0.029

| rho | Selected nominals | Selected trials | Capture rate | 95% Wilson CI | Conservative target met |
|---:|---:|---:|---:|---:|---:|
| 0.7 | 6 | 60 | 0.517 | [0.393, 0.638] | False |
| 0.8 | 0 | 0 | -- | [--, --] | False |
| 0.9 | 0 | 0 | -- | [--, --] | False |

## Decision

The 4D descriptor is retained as a compact, physically interpretable state because it provides useful discrimination on unseen nominal conditions. It must not be described as sufficient from this experiment.

None of rho = 0.7, 0.8, or 0.9 yields an independently validated capture subset whose Wilson lower bound reaches the requested threshold. Calibration does not repair the high-probability tail. Therefore the saved estimator is marked `diagnostic_only` and `planner_ready=False`; a capture-region-constrained planner should not yet use it as a reliability constraint.

The next experiment should target additional independent samples near the observed high-score tail and boundary, followed by a fully held-out confirmation set. The current result is compatible with sparse coverage, residual stochasticity, or omitted state dependence; it does not by itself identify which explanation dominates.
