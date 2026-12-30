# Phase-4C contact-phase boundary repeat

## Protocol

- Protocol: `phase4c-phase-boundary-repeat-v1`.
- SHA-256: `a6fcf54efa90ce8f6a61b420f79bc6b79387ded37cf5e9ff7be4fbe2a102b424`.
- Parent nominal phase protocol SHA-256: `9ccbb44a054c8e66e9be832c7fcf38d6f9090e0b9735d43338c8a417d280ae9f`.
- Fixed trajectory: v=1.25 m/s, dz=0 mm.
- Fixed initial hook displacement: 1.0 deg; initial hook rate: 0 rad/s.
- Selected nominal wait phases: 0, 30, 60, 90 deg, covering the E-S-E boundary and one outer escape point.
- 10 paired disturbances per phase; the same drone position, velocity, and pitch perturbation is reused across all four phase conditions.
- Hook angle is not randomized because it is the intervention variable.
- This is a post-hoc exploratory mechanism repeat, not an independent confirmatory dataset.

## Results

| Wait phase (deg) | Sustained | Rate | Wilson 95% CI | Realized phi range (deg) | Realized A range (deg) | dbeta range (deg/s) | Mean I_lock (mm s) |
|---:|---:|---:|:---:|:---:|:---:|:---:|---:|
| 0 | 5/10 | 0.50 | [0.24, 0.76] | [75.03, 106.51] | [2.82, 4.51] | [-21.81, -13.64] | 3.685 |
| 30 | 5/10 | 0.50 | [0.24, 0.76] | [78.61, 106.97] | [2.61, 4.77] | [-23.51, -12.87] | 3.700 |
| 60 | 3/10 | 0.30 | [0.11, 0.60] | [84.25, 105.04] | [2.62, 4.88] | [-24.12, -12.94] | 2.640 |
| 90 | 0/10 | 0.00 | [0.00, 0.28] | [82.11, 102.46] | [2.72, 4.47] | [-22.05, -13.15] | 0.894 |

## Paired transitions

`01` means only the later wait phase captures; `10` means only the earlier phase captures.

| Phase pair (deg) | 00 | 01 | 10 | 11 |
|:---:|---:|---:|---:|---:|
| 0 / 30 | 3 | 2 | 2 | 3 |
| 30 / 60 | 3 | 2 | 4 | 1 |
| 60 / 90 | 7 | 0 | 3 | 0 |

## Realized-state model comparison

Models use leave-one-repeat-out predictions, so all four phase interventions from one disturbance realization are held out together.

| Model | AUC | Balanced accuracy | Brier | Log loss |
|:---|---:|---:|---:|---:|
| R0 commanded wait phase | 0.652 | 0.600 | 0.208 | 0.591 |
| R1 contact amplitude | 0.621 | 0.501 | 0.215 | 0.613 |
| R2 realized contact phase | 0.821 | 0.657 | 0.161 | 0.480 |
| R3 phase+amplitude | 0.835 | 0.695 | 0.155 | 0.454 |
| R4 beta+dbeta | 0.835 | 0.715 | 0.153 | 0.449 |
| R5 vn+vt+amplitude | 0.880 | 0.734 | 0.134 | 0.400 |
| R6 vn+vt+amplitude+phase | 0.869 | 0.734 | 0.138 | 0.408 |

## Diagnosis

- The nominal selected outcomes are `ESEE`.
- The 30 deg phase condition achieves 5/10 capture, compared with 5/10 at 0 deg and 3/10 at 60 deg.
- All repeated first contacts have negative dbeta_c: True. Therefore angular-rate sign cannot explain any observed S/E difference in this experiment.
- Successful trials have realized phi_c=81.88+/-4.79 deg, versus 92.74+/-8.68 deg for escape.
- Descriptively, phi_c<=90 deg gives 12/21 capture, whereas phi_c>90 deg gives 1/19.
- Realized phase predicts the held-out outcomes substantially better than commanded wait phase or amplitude alone. Adding phase to the contact-kinematic model does not improve it further, which is expected because vn/vt partly mediate how hook phase changes the first-contact interaction.
- The relevant comparison is the complete realized contact state (beta_c, dbeta_c), or equivalently phase conditioned on amplitude. The table reports both phase and amplitude ranges so that a phase effect is not inferred from the commanded wait alone.
- This repeat is the predeclared stopping point. No additional phase points, speeds, or hook lengths are added after seeing these outcomes.
