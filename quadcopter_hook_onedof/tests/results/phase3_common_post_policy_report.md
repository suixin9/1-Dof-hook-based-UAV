# Phase-3 common post-contact policy

## Frozen construction

- Preserve the original reference for 0.70 s after the trajectory event, covering the complete 0.60 s sustained-capture window.
- Complete the lift at 3.00 s after the event with a seventh-order segment that matches position, velocity, acceleration, and jerk.
- Join constant-speed 2.00 m/s cruise with zero terminal acceleration and jerk.
- The same transformation is applied to every comparison method.

## Reference diagnostics

| Speed | Method | Original peak (N) | Common peak (N) | Original/common completion jerk |
|---:|:---|---:|---:|---:|
| 1.25 | COM | 7.92 | 7.92 | 73.8/15.0 |
| 1.25 | COM+Offset | 7.92 | 7.92 | 73.8/15.0 |
| 1.25 | HT-Point | 36.14 | 9.54 | 4640.4/15.0 |
| 1.25 | HT-Offset | 36.14 | 9.55 | 4640.8/15.0 |
| 1.50 | COM | 8.07 | 8.07 | 71.9/16.0 |
| 1.50 | COM+Offset | 8.07 | 8.07 | 71.9/16.0 |
| 1.50 | HT-Point | 28.74 | 16.30 | 3651.3/15.7 |
| 1.50 | HT-Offset | 28.74 | 16.30 | 3651.6/15.7 |
| 1.75 | COM | 8.24 | 8.24 | 78.9/16.7 |
| 1.75 | COM+Offset | 8.24 | 8.24 | 78.9/16.7 |
| 1.75 | HT-Point | 19.65 | 19.65 | 1777.1/16.4 |
| 1.75 | HT-Offset | 19.65 | 19.65 | 1777.3/16.4 |

## Checks

- Maximum preserved-window position/velocity/acceleration error: 0.00e+00/0.00e+00/0.00e+00.
- Maximum common-policy reference thrust over all rows: 19.65 N.
- The former 36.14 N HT-Point full-horizon spike is removed without changing the frozen capture-evolution interval.
- These are reference diagnostics; the 20 N pre-contact candidate threshold remains a planning heuristic rather than a hardware rating.
