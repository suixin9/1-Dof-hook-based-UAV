# Frozen Phase-3 retention scorer

- Descriptor: `x_G = [v_n,G, v_t,G, beta_G, dbeta_G]`.
- Training set: 857 engagement trials (302 retained, 555 escaped).
- Model: 400-tree random forest exported to a pure-NumPy scorer.
- Output: uncalibrated retention score `s_R(x_G)`, used only for ranking.
- Portable-export maximum score error: 2.22e-16.

## Existing grouped validation

- AUC: 0.841 +/- 0.079.
- Mean within-mixed-nominal AUC: 0.714.
- OOB diagnostic AUC/Brier after final all-data fit: 0.957/0.083.

## Frozen rollout horizon

- Entry-delay Q90/Q95/Q99: 0.3423/0.3589/0.3862 s.
- Rule: `ceil((Q95 + 0.04) / 0.01) * 0.01`.
- Frozen horizon after first contact: **0.40 s**.
- Historical entry coverage: 99.77%.

## Frozen command support

- Delta p_z: [-9.98, 9.95] mm.
- v_n: [0.501, 1.099] m/s.
- v_t: [0.050, 0.250] m/s.

## Feature importance (diagnostic only)

- `entry_vn`: 0.161
- `entry_vt`: 0.201
- `entry_beta`: 0.450
- `entry_dbeta`: 0.188
