# Phase-4B boundary robustness study

## Protocol

- Protocol: `phase4b-boundary-robustness-v1`.
- SHA-256: `772c539883efbf4ab31552d263b1c9ae51c3a4d4ce0b55d77bfe19decd8b32fd`.
- Parent nominal protocol SHA-256: `bdbb4cebe64d617cede11122b7103b056d86003b6f41725028f0d86260b97cd6`.
- Selected 15 speed-offset combinations at both endpoints of every adjacent nominal S/non-S transition.
- 10 paired perturbations per combination; 150 rigid-hook outcomes in total.
- Independent root seed: 20260923.
- Perturbation bounds match the Phase-3 final test: position +/-10 mm, velocity +/-0.03 m/s, drone pitch +/-2 deg, and passive-hook angle +/-3 deg.
- Offsets share the same perturbation within each speed/repeat pair.
- This is a post-hoc exploratory robustness study, not a replacement for the frozen final dataset.

## Capture rates

| Speed (m/s) | dz (mm) | Sustained | Rate | Wilson 95% CI | Mean positive lock integral (mm s) | Mean contact duty |
|---:|---:|---:|---:|:---:|---:|---:|
| 0.10 | -10 | 0/10 | 0.00 | [0.00, 0.28] | 1.326 | 0.028 |
| 0.10 | -5 | 10/10 | 1.00 | [0.72, 1.00] | 8.501 | 1.000 |
| 0.10 | +10 | 10/10 | 1.00 | [0.72, 1.00] | 6.556 | 0.919 |
| 0.10 | +15 | 0/10 | 0.00 | [0.00, 0.28] | 1.486 | 0.165 |
| 0.50 | +0 | 0/10 | 0.00 | [0.00, 0.28] | 0.885 | 0.131 |
| 0.50 | +5 | 10/10 | 1.00 | [0.72, 1.00] | 6.368 | 0.740 |
| 1.25 | +0 | 4/10 | 0.40 | [0.17, 0.69] | 3.623 | 0.588 |
| 1.25 | +5 | 10/10 | 1.00 | [0.72, 1.00] | 6.987 | 0.850 |
| 1.50 | -5 | 0/10 | 0.00 | [0.00, 0.28] | 0.678 | 0.090 |
| 1.50 | +0 | 8/10 | 0.80 | [0.49, 0.94] | 5.460 | 0.762 |
| 1.75 | -10 | 3/10 | 0.30 | [0.11, 0.60] | 3.505 | 0.469 |
| 1.75 | -5 | 2/10 | 0.20 | [0.06, 0.51] | 1.944 | 0.269 |
| 1.75 | +0 | 6/10 | 0.60 | [0.31, 0.83] | 4.691 | 0.616 |
| 1.75 | +5 | 4/10 | 0.40 | [0.17, 0.69] | 4.046 | 0.513 |
| 1.75 | +10 | 10/10 | 1.00 | [0.72, 1.00] | 7.311 | 0.894 |

## Paired transitions

`01` means only the higher-offset endpoint captures; `10` means only the lower-offset endpoint captures.

| Speed (m/s) | Adjacent offsets (mm) | Nominal | 00 | 01 | 10 | 11 |
|---:|:---:|:---:|---:|---:|---:|---:|
| 0.10 | -10 / -5 | E -> S | 0 | 10 | 0 | 0 |
| 0.10 | +10 / +15 | S -> E | 0 | 0 | 10 | 0 |
| 0.50 | +0 / +5 | E -> S | 0 | 10 | 0 | 0 |
| 1.25 | +0 / +5 | E -> S | 0 | 6 | 0 | 4 |
| 1.50 | -5 / +0 | E -> S | 2 | 8 | 0 | 0 |
| 1.75 | -10 / -5 | E -> S | 6 | 1 | 2 | 1 |
| 1.75 | +0 / +5 | S -> E | 2 | 2 | 4 | 2 |
| 1.75 | +5 / +10 | E -> S | 0 | 6 | 0 | 4 |

## Diagnosis

- At 0.10 m/s, moving from -10 to -5 mm changes the perturbed capture rate by +1.00; paired counts are 01=10 and 10=0.
- At 0.50 m/s, moving from +0 to +5 mm changes the perturbed capture rate by +1.00; paired counts are 01=10 and 10=0.
- At 1.25 m/s, moving from +0 to +5 mm changes the perturbed capture rate by +0.60; paired counts are 01=6 and 10=0.
- At 1.50 m/s, moving from -5 to +0 mm changes the perturbed capture rate by +0.80; paired counts are 01=8 and 10=0.
- At 1.75 m/s, moving from -10 to -5 mm changes the perturbed capture rate by -0.10; paired counts are 01=1 and 10=2.
- At 1.75 m/s, moving from +5 to +10 mm changes the perturbed capture rate by +0.60; paired counts are 01=6 and 10=0.
- At 1.25 m/s, the central mechanism comparison changes from 4/10 at 0 mm to 10/10 at +5 mm. The paired transition balance is 01=6 versus 10=0.
- In the same 1.25 m/s comparison, the mean positive lock-margin integral rises from 3.623 to 6.987 mm s, and mean contact duty rises from 0.588 to 0.850.
- The 0.10 m/s upper boundary reverses from 10/10 at +10 mm to 0/10 at +15 mm, demonstrating a finite retention band in the sampled low-speed grid rather than a monotonic benefit from increasing height.
- At 0.75 and 1.00 m/s every sampled nominal offset escaped, while the 1.75 m/s row contains local reversals. A simple speed-only or monotonic offset-only explanation is therefore not supported by this grid.
- The nominal map and this boundary replay should be interpreted together: the height margin changes post-contact lock residence, while the nonmonotonic speed bands show that passive-hook phase and hybrid contact timing also matter.
- Stop rule reached: this study tests the selected boundaries with the predeclared small perturbation budget. No broader state search or hook-length sweep is triggered.
