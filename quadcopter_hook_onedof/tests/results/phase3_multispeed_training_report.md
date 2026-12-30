# Phase-3 multispeed retention training support

## Frozen protocol

- Task approach speeds: 1.25, 1.50, 1.75 m/s.
- Candidate grid per speed: 5 height x 6 pitch x 3 yaw.
- Every candidate preserves the task-level capture-speed magnitude exactly.
- Pre-contact feasibility: tension >= 0.05 N and reference thrust <= 20.0 N.
- Training design: 20 nominal conditions per speed, selected only by nominal x_G diversity; 8 paired perturbations per condition.
- Training perturbation seed: 20261008.

## Feasibility scope

- The pre-contact interval contains only samples before the first `geom_load` mode; the first loaded sample is excluded.
- The 20 N threshold is a candidate-planning heuristic, not a claimed whole-task actuator limit. Full-horizon reference peaks are retained only as diagnostics.
- HT-Point at 1.25 m/s: pre-contact/full-horizon reference thrust = 6.58/36.14 N.
- HT-Point at 1.50 m/s: pre-contact/full-horizon reference thrust = 9.36/28.74 N.
- HT-Point at 1.75 m/s: pre-contact/full-horizon reference thrust = 12.23/19.65 N.

## Candidate-map coverage

- 1.25 m/s: 90/90 feasible, 55 lock entries, 20 selected training conditions.
- 1.50 m/s: 60/90 feasible, 38 lock entries, 20 selected training conditions.
- 1.75 m/s: 45/90 feasible, 27 lock entries, 20 selected training conditions.

## Rigid-hook training outcomes

- 1.25 m/s: N/E/S = 16/106/38 over 160 trials.
- 1.50 m/s: N/E/S = 26/93/41 over 160 trials.
- 1.75 m/s: N/E/S = 27/98/35 over 160 trials.
