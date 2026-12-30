# Phase-4 geometry-origin audit

## Question

Does the +10 mm command compensate a fixed mismatch between the planner's hook/target points and the MuJoCo sites or collision geometry?

## Static coordinate audit

- Planner tip to `hook0_tip` site error: 0.000071 mm.
- Planner target to `payload_hook_point` site error: 0.008760 mm.
- At dp_z=0, the hook site relative to the payload target in the payload frame is (29.968, -29.024, -30.000) mm.
- The analysis lock box center is (x,z)=(25,-30) mm. The zero command's vertical error from that center is 0.000000 mm (horizontal x error 4.968 mm).
- The drone and payload sites extend beyond the nearest axial collision surface extrema by only 2.500 and 3.117 mm, respectively.
- The payload hook free centerline endpoint is -41.121 mm below the target site. This is not a hidden 10 mm shift; the planner already uses explicit x/y/height margins to place the drone hook inside the capture geometry.
- There is no MuJoCo `throat` site. The rectangular lock region is an analysis criterion defined in code, not a collision object or planner target.

## Quasistatic sweep

Deterministic approach speed: 0.10 m/s.

| dz (mm) | Outcome | Contact | Entered lock | Held at 0.6 s | End margin (mm) | Contact ratio | S_win | F_peak (N) |
|---:|:---:|:---|:---:|:---:|---:|---:|---:|---:|
| -15 | E | hook_hook | True | False | -30.00 | 0.038 | 0.0148 | 1.295 |
| -10 | E | hook_hook | True | False | -30.00 | 0.009 | nan | 0.182 |
| -5 | S | hook_hook | True | True | 13.98 | 0.857 | 0.0213 | 1.549 |
| +0 | S | hook_hook | True | True | 13.96 | 0.863 | 0.0085 | 1.913 |
| +5 | S | hook_hook | True | True | 13.98 | 0.894 | 0.0313 | 1.546 |
| +10 | S | hook_hook | True | True | 14.00 | 0.916 | 0.0591 | 1.936 |
| +15 | E | hook_hook | True | False | -30.00 | 0.050 | 0.0373 | 0.944 |
| +20 | E | hook_hook | True | False | -30.00 | 0.020 | 0.0272 | 0.450 |

- Sustained captures: 4/8 offsets.
- At 0 mm: outcome=S, end lock margin=13.96 mm, S_win=0.0085, F_peak=1.913 N.
- At +10 mm: outcome=S, end lock margin=14.00 mm, S_win=0.0591, F_peak=1.936 N.

## Decision

- **A 10 mm planner-site or target-site coordinate bug is not supported.** Both planner offsets reproduce the MuJoCo sites to numerical precision, and the nominal zero command is vertically centered in the declared lock region.
- The reference-redefinition A/B test is therefore not triggered. Redefining the target by +10 mm without an independently measured 10 mm mismatch would be algebraically identical to relabeling the existing +10 mm command.
- At 0.10 m/s, both 0 mm and +10 mm produce sustained capture, and the successful interval spans -5 to +10 mm. A +10 mm correction is therefore not necessary in the low-speed limit.
- The +10 mm case has a higher contact ratio (0.916 versus 0.863), whereas 0 mm has lower swing (0.0085 versus 0.0591) and slightly lower peak force (1.913 versus 1.936 N). Thus +10 mm does not dominate the nominal command in the low-speed audit.
- The +10 mm preference observed in high-speed selection is consistent with a dynamic/geometric retention margin within the hook cavity; it is not evidence of a planner-to-MuJoCo reference-origin correction.
