# Frozen multispeed retention scorer

- Descriptor remains `x_G = [v_n,G, v_t,G, beta_G, dbeta_G]`.
- Output remains an uncalibrated ranking score `s_R(x_G)`.
- Combined trials: 1380 (900 old + 480 multispeed).
- Engaged trials: 1268 (416 retained, 852 escaped).
- Grouped CV AUC: 0.874 +/- 0.017.
- Grouped CV Brier: 0.142 +/- 0.012.
- Mean within-mixed-nominal AUC: 0.784 over 46 groups.
- OOB AUC/Brier: 0.958/0.083.
- Portable-export maximum error: 2.22e-16.

## Leave-one-speed-out diagnostics

- 1.25 m/s: n=144, E/S=106/38, AUC=0.844, Brier=0.153.
- 1.50 m/s: n=134, E/S=93/41, AUC=0.926, Brier=0.082.
- 1.75 m/s: n=133, E/S=98/35, AUC=0.906, Brier=0.111.

## Frozen rollout

- Entry-delay Q90/Q95/Q99: 0.3329/0.3469/0.3845 s.
- Frozen horizon after first contact: 0.39 s.
- Historical coverage: 99.68%.

## Feature importance (diagnostic only)

- `entry_vn`: 0.215
- `entry_vt`: 0.176
- `entry_beta`: 0.411
- `entry_dbeta`: 0.198
