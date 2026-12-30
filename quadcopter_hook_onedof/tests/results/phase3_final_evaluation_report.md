# Phase-3 independent final evaluation

## Protocol integrity

- Protocol: `phase3_independent_final_v2`.
- SHA-256: `5eadb25837da6604a8f22fae5244cb9cd18dca6587fad623b7f1379836ad508d`.
- Frozen scorer, candidate support, rollout, controller, common post-contact policy, capture criterion, and all 120 perturbations passed hash verification.
- Protocol v1 was archived before any outcome was saved because a derived COM hook-reference logging array was not extended with the common completion. The logging-only defect was fixed and v2 used an entirely new seed list.
- Design: 3 speeds x 4 paired methods x 40 unseen perturbations = 480 outcomes.

## Sustained capture

| Speed (m/s) | Method | N/E/S | Rate | 95% Wilson CI |
|---:|:---|---:|---:|:---|
| 1.25 | COM+Offset | 0/40/0 | 0.000 | [0.000, 0.088] |
| 1.25 | HT-Point | 0/28/12 | 0.300 | [0.181, 0.454] |
| 1.25 | HT-Offset | 0/0/40 | 1.000 | [0.912, 1.000] |
| 1.25 | HT-Retention | 0/0/40 | 1.000 | [0.912, 1.000] |
| 1.50 | COM+Offset | 0/40/0 | 0.000 | [0.000, 0.088] |
| 1.50 | HT-Point | 0/10/30 | 0.750 | [0.598, 0.858] |
| 1.50 | HT-Offset | 0/0/40 | 1.000 | [0.912, 1.000] |
| 1.50 | HT-Retention | 0/0/40 | 1.000 | [0.912, 1.000] |
| 1.75 | COM+Offset | 0/22/18 | 0.450 | [0.307, 0.602] |
| 1.75 | HT-Point | 0/9/31 | 0.775 | [0.625, 0.877] |
| 1.75 | HT-Offset | 0/1/39 | 0.975 | [0.871, 0.996] |
| 1.75 | HT-Retention | 0/1/39 | 0.975 | [0.871, 0.996] |
| Pooled | COM+Offset | 0/102/18 | 0.150 | [0.097, 0.225] |
| Pooled | HT-Point | 0/47/73 | 0.608 | [0.519, 0.691] |
| Pooled | HT-Offset | 0/1/119 | 0.992 | [0.954, 0.999] |
| Pooled | HT-Retention | 0/1/119 | 0.992 | [0.954, 0.999] |

## Paired HT-Offset vs. HT-Retention

| Speed (m/s) | 00 | 01 | 10 | 11 | Difference | Exact p |
|---:|---:|---:|---:|---:|---:|---:|
| 1.25 | 0 | 0 | 0 | 40 | +0.000 | 1.0000 |
| 1.50 | 0 | 0 | 0 | 40 | +0.000 | 1.0000 |
| 1.75 | 1 | 0 | 0 | 39 | +0.000 | 1.0000 |
| Pooled | 1 | 0 | 0 | 119 | +0.000 | 1.0000 |

Here 01 denotes an HT-Offset failure corrected by HT-Retention; 10 denotes the reverse. The exact p-value is the two-sided exact McNemar/binomial test.

## Successful-trial quality

| Method | Successful | S_win median [IQR] | F_peak median [IQR] (N) |
|:---|---:|:---|:---|
| COM+Offset | 18 | 0.314 [0.313, 0.315] | 4.086 [3.977, 4.160] |
| HT-Point | 73 | 0.181 [0.150, 0.190] | 3.554 [3.339, 3.697] |
| HT-Offset | 119 | 0.166 [0.151, 0.208] | 2.467 [2.195, 2.659] |
| HT-Retention | 119 | 0.166 [0.151, 0.204] | 2.475 [2.177, 2.706] |

Paired HT-Retention minus HT-Offset differences:

- s_win: common-success n=119, median difference=+0.0000, nonzero pairs=9 (improved/worsened=9/0), nonzero median=-0.0224, mean over all pairs=-0.0012, Wilcoxon p=0.0077. Negative differences are lower/better.
- force_peak: common-success n=119, median difference=+0.0000, nonzero pairs=9 (improved/worsened=4/5), nonzero median=+0.8175, mean over all pairs=+0.0268, Wilcoxon p=0.1731. Negative differences are lower/better.

## HT-Retention selections

- 1.25: (+5 mm, +0 deg, +0 deg): 3, (+10 mm, +0 deg, +0 deg): 37.
- 1.50: (+10 mm, +0 deg, +0 deg): 40.
- 1.75: (+0 mm, +0 deg, +0 deg): 5, (+10 mm, +0 deg, -8 deg): 1, (+10 mm, +0 deg, +0 deg): 34.
- Pooled: (+0 mm, +0 deg, +0 deg): 5, (+5 mm, +0 deg, +0 deg): 3, (+10 mm, +0 deg, -8 deg): 1, (+10 mm, +0 deg, +0 deg): 111.

## Frozen decision

**Case C. The independent data do not establish added value of online selection over the fixed +10 mm correction. The defensible paper claim is hook-tip planning plus engagement-retention analysis and an independently validated robust geometric correction; the scorer remains diagnostic. The few adaptive deviations reduce swing but introduce a mixed force response, so they do not support a general transition-quality claim.**

This decision was generated from the predeclared endpoints without changing the scorer, candidate grid, rollout horizon, offset, controller, or seeds.
