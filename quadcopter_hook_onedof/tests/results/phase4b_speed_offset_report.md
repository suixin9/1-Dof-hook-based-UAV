# Phase-4B speed-offset retention mechanism study

## Protocol

- Protocol: `phase4b-speed-offset-mechanism-v1`.
- SHA-256: `bdbb4cebe64d617cede11122b7103b056d86003b6f41725028f0d86260b97cd6`.
- Deterministic nominal cases only; no perturbations or model refitting.
- Speeds: 0.10, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75 m/s.
- Height offsets: -10, -5, +0, +5, +10, +15 mm.
- All cases use the frozen common post-capture policy and the existing N/E/S outcome definition.
- This is a post-hoc mechanism study and does not alter the independent Phase-3 final evaluation.

## Outcome map

| Speed (m/s) | -10 mm | -5 mm | +0 mm | +5 mm | +10 mm | +15 mm | Sustained offsets (mm) |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 0.10 | E | S | S | S | S | E | -5, +0, +5, +10 |
| 0.50 | E | E | E | S | S | S | +5, +10, +15 |
| 0.75 | E | E | E | E | E | E | none |
| 1.00 | E | E | E | E | E | E | none |
| 1.25 | E | E | E | S | S | S | +5, +10, +15 |
| 1.50 | E | E | S | S | S | S | +0, +5, +10, +15 |
| 1.75 | E | S | S | E | S | S | -5, +0, +10, +15 |

## First-contact phase at zero offset

| Speed (m/s) | Outcome | beta_c (deg) | dbeta_c (deg/s) | Contact phase (s) | Entry delay (s) | Positive lock integral (mm s) |
|---:|:---:|---:|---:|---:|---:|---:|
| 0.10 | S | 1.95 | 17.10 | 0.1830 | 0.0199 | 7.814 |
| 0.50 | E | -0.20 | 4.48 | 0.0180 | 0.1530 | 0.898 |
| 0.75 | E | 0.19 | -14.42 | 0.0050 | 0.1434 | 0.881 |
| 1.00 | E | -0.18 | -12.94 | 0.0080 | 0.1179 | 0.713 |
| 1.25 | E | -0.13 | -16.41 | 0.0040 | 0.1107 | 0.771 |
| 1.50 | S | 0.35 | 5.12 | -0.0010 | 0.1178 | 6.470 |
| 1.75 | S | -0.22 | -0.55 | -0.0070 | 0.1003 | 6.838 |

## Contact evolution at 1.25 m/s

| dz (mm) | Outcome | beta_c (deg) | dbeta_c (deg/s) | Entry delay (s) | d_lock,max (mm) | Positive integral (mm s) | Contact duty | Exit after entry (s) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| +0 | E | -0.13 | -16.41 | 0.1107 | 15.41 | 0.771 | 0.173 | 0.2000 |
| +5 | S | -0.19 | -16.04 | 0.0940 | 15.20 | 6.977 | 0.840 | nan |
| +10 | S | -0.26 | -0.64 | 0.0785 | 15.45 | 7.145 | 0.872 | nan |

## Mechanism diagnosis

- A positive height margin converts zero-offset failure into sustained capture at 0.50, 1.25 m/s. This supports a speed-dependent retention margin.
- At zero offset, beta_c spans -0.22 to 1.95 deg and dbeta_c spans -16.41 to 17.10 deg/s across speed. The outcome sequence should be read together with this changing passive-hook phase, not as a monotonic speed-only effect.
- The 1.25 m/s d_lock traces directly test whether 0 mm enters and then loses the lock region while +5/+10 mm retain it; the measured outcomes above, rather than the command offset alone, determine whether that mechanism is supported.
- At 1.25 m/s, 0 mm reaches a peak d_lock of 15.41 mm but exits the lock region 0.200 s after first contact. The +5 and +10 mm cases remain in the lock region through the analysis window and both end in sustained capture.
- The coherent adjacent S/E transitions triggered the predeclared small boundary perturbation study reported in `phase4b_boundary_robustness_report.md`. No broader state search or hook-length sweep is triggered.
