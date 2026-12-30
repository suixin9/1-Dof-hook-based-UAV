# Phase-4C passive-hook contact-phase study

## Question

Does sustained capture depend on the passive-hook oscillation phase at first contact, after avoiding the speed/offset confounding in the Phase-4B map?

## Phase definition

- Effective pendulum length: 0.400 m.
- omega_n=sqrt(g/L)=4.9523 rad/s; T_n=1.2687 s.
- phi_c=atan2(-dbeta_c/omega_n, beta_c).
- A_c=sqrt(beta_c^2+(dbeta_c/omega_n)^2).

## Zero-cost stratified sign check

| Speed | dz (mm) | Total S/10 | dbeta>0 S/n | dbeta<0 S/n |
|---:|---:|---:|---:|---:|
| 0.10 | -10 | 0/10 | 0/10 | 0/0 |
| 0.10 | -5 | 10/10 | 10/10 | 0/0 |
| 0.10 | +10 | 10/10 | 10/10 | 0/0 |
| 0.10 | +15 | 0/10 | 0/10 | 0/0 |
| 0.50 | +0 | 0/10 | 0/10 | 0/0 |
| 0.50 | +5 | 10/10 | 10/10 | 0/0 |
| 1.25 | +0 | 4/10 | 0/0 | 4/10 |
| 1.25 | +5 | 10/10 | 1/1 | 9/9 |
| 1.50 | -5 | 0/10 | 0/5 | 0/5 |
| 1.50 | +0 | 8/10 | 3/5 | 5/5 |
| 1.75 | -10 | 3/10 | 2/4 | 1/6 |
| 1.75 | -5 | 2/10 | 0/4 | 2/6 |
| 1.75 | +0 | 6/10 | 2/3 | 4/7 |
| 1.75 | +5 | 4/10 | 0/3 | 4/7 |
| 1.75 | +10 | 10/10 | 0/0 | 10/10 |

## Grouped-CV model comparison on existing 150 trials

Groups are speed-offset conditions; all repeats from one condition remain in the same fold.

| Model | AUC | Balanced accuracy | Brier | Log loss |
|:---|---:|---:|---:|---:|
| M1 sign(dbeta) | 0.298 | 0.294 | 0.324 | 0.852 |
| M2 beta+dbeta | 0.269 | 0.294 | 0.343 | 0.916 |
| M3 circular phase | 0.318 | 0.387 | 0.344 | 0.923 |
| M4 phase+amplitude | 0.410 | 0.550 | 0.317 | 0.865 |
| C0 speed+offset | 0.308 | 0.364 | 0.342 | 1.022 |
| C1 covariates+sign | 0.412 | 0.466 | 0.351 | 1.044 |
| C2 covariates+phase+amplitude | 0.454 | 0.468 | 0.351 | 1.040 |

## Controlled phase sweep

- Fixed trajectory: v=1.25 m/s, dz=0 mm, pitch=yaw=0.
- Intervention: prepend an integer-step hover wait before the identical approach trajectory; initial hook displacement is fixed within each amplitude sweep and initial hook rate is zero.
- Waits span one nominal period in 12 equal phase increments.
- Protocol SHA-256: `9ccbb44a054c8e66e9be832c7fcf38d6f9090e0b9735d43338c8a417d280ae9f`.

| Initial A (deg) | Wait phase (deg) | Wait (s) | Realized phi_c (deg) | Realized A_c (deg) | dbeta_c (deg/s) | Outcome | I_lock (mm s) |
|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 0 | 0.000 | 86.71 | 3.57 | -17.65 | E | 1.316 |
| 1 | 30 | 0.110 | 89.61 | 3.69 | -18.28 | S | 6.100 |
| 1 | 60 | 0.210 | 92.50 | 3.74 | -18.49 | E | 0.807 |
| 1 | 90 | 0.320 | 95.81 | 3.68 | -18.12 | E | 0.837 |
| 1 | 120 | 0.420 | 98.03 | 3.55 | -17.42 | E | 0.802 |
| 1 | 150 | 0.530 | 99.36 | 3.36 | -16.40 | E | 0.837 |
| 1 | 180 | 0.630 | 98.84 | 3.17 | -15.53 | E | 0.782 |
| 1 | 210 | 0.740 | 98.21 | 3.10 | -15.21 | E | 0.745 |
| 1 | 240 | 0.850 | 97.46 | 3.05 | -15.00 | E | 0.715 |
| 1 | 270 | 0.950 | 97.59 | 3.06 | -15.03 | E | 0.718 |
| 1 | 300 | 1.060 | 97.75 | 3.07 | -15.06 | E | 0.726 |
| 1 | 330 | 1.160 | 97.70 | 3.07 | -15.05 | E | 0.723 |
| 3 | 0 | 0.000 | 77.87 | 4.19 | -20.27 | E | 1.306 |
| 3 | 30 | 0.110 | 85.40 | 4.48 | -22.13 | S | 6.253 |
| 3 | 60 | 0.210 | 92.78 | 4.58 | -22.64 | E | 1.347 |
| 3 | 90 | 0.320 | 100.58 | 4.44 | -21.61 | E | 0.830 |
| 3 | 120 | 0.420 | 106.75 | 4.12 | -19.55 | E | 0.661 |
| 3 | 150 | 0.530 | 111.81 | 3.60 | -16.57 | E | 0.595 |
| 3 | 180 | 0.630 | 113.11 | 3.05 | -13.91 | E | 0.609 |
| 3 | 210 | 0.740 | 112.27 | 2.81 | -12.87 | E | 0.655 |
| 3 | 240 | 0.850 | 111.39 | 2.71 | -12.48 | E | 0.607 |
| 3 | 270 | 0.950 | 111.67 | 2.73 | -12.57 | E | 0.615 |
| 3 | 300 | 1.060 | 111.87 | 2.75 | -12.63 | E | 0.616 |
| 3 | 330 | 1.160 | 111.80 | 2.74 | -12.60 | E | 0.617 |

## Diagnosis

- Initial 1 deg sweep: circular outcome sequence `ESEEEEEEEEEE`, 2 S/E transitions; realized A_c range 3.05-3.74 deg.
- Initial 3 deg sweep: circular outcome sequence `ESEEEEEEEEEE`, 2 S/E transitions; realized A_c range 2.71-4.58 deg.
- At least one fixed-initial-amplitude sweep contains both sustained and escaped outcomes under the same post-wait approach trajectory. This nominal intervention signal triggered the paired boundary repeat in `phase4c_phase_repeat_report.md`.
- The grouped-CV scores on the existing 150 trials are weak, so no universal phase-only capture law is supported across different speeds and offsets.
- The sign of dbeta_c is assessed separately from the full circular phase. A sign-only rule is rejected if either sign contains both outcomes within a fixed condition or if the controlled sweep changes outcome without a sign change.
- Because hover waiting can slightly change the realized contact amplitude, phase claims must be conditioned on the reported A_c ranges rather than the commanded initial angle alone.
