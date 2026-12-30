# Phase-3 multispeed protocol sanity

## Frozen checks

- Minimum lock-entry candidates per speed: 20.
- Entry diversity requires at least 20 distinct states and full rank in the frozen four-dimensional descriptor.
- Commanded capture-speed tolerance: 1e-10 m/s.
- Selection uses only pre-contact feasibility, lock-entry rollout state, the frozen score, and the frozen jerk tie-break.

## Per-speed results

### 1.25 m/s

- Candidates/feasible/lock-entry: 90/90/55; distinct entry states 55, centered rank 4.
- Entry-state spans `[vn, vt, beta, dbeta] = [1.991, 1.515, 0.640, 4.661]`.
- HT-Point score: 0.477; selected score: 0.974.
- Selected command: dz=+10.0 mm, pitch=+0.0 deg, yaw=+0.0 deg, speed=1.25 m/s.
- Training-domain rigid-hook diagnostic for that command: N/E/S=0/0/8 over 8 trials.

### 1.50 m/s

- Candidates/feasible/lock-entry: 90/60/38; distinct entry states 38, centered rank 4.
- Entry-state spans `[vn, vt, beta, dbeta] = [1.514, 0.393, 0.497, 3.653]`.
- HT-Point score: 0.913; selected score: 0.986.
- Selected command: dz=+10.0 mm, pitch=+0.0 deg, yaw=+0.0 deg, speed=1.50 m/s.
- Training-domain rigid-hook diagnostic for that command: N/E/S=0/0/8 over 8 trials.

### 1.75 m/s

- Candidates/feasible/lock-entry: 90/45/27; distinct entry states 27, centered rank 4.
- Entry-state spans `[vn, vt, beta, dbeta] = [1.710, 0.597, 0.527, 3.663]`.
- HT-Point score: 0.843; selected score: 0.968.
- Selected command: dz=+10.0 mm, pitch=+0.0 deg, yaw=+0.0 deg, speed=1.75 m/s.
- Training-domain rigid-hook diagnostic for that command: N/E/S=0/0/8 over 8 trials.

## Regression and decision

- Maximum speed error over all 270 candidates: 2.22e-16 m/s.
- Nominal 87 outcomes remain E/S=10/0; new-score median/range is 0.142 [0.011, 0.311].
- Gates: candidate count=PASS, entry diversity=PASS, speed preservation=PASS, nominal-87 regression=PASS.
- **Protocol sanity: PASS.**
- All three selected candidates lie at the prescribed +10 mm height boundary. This saturation is recorded explicitly; the capture window is kept frozen for the independent test rather than expanded after seeing training outcomes.
- The 8/8 training-domain diagnostics are regression checks only and are not independent evidence of final performance.
