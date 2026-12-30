# Phase-3 retention-selector sanity check

## Frozen method

- Candidate grid: 5 levels per command dimension, clipped to the Phase-2B support.
- Rollout horizon: 0.40 s after first contact.
- Pre-contact feasibility: T_min >= 0.05 N and reference thrust <= 20.0 N.
- Ranking: maximum entry-state retention score; jerk tie-break within 0.01 score.

## Nominal 87 regression gate

- Candidates: 100; feasible: 100; lock entry: 78.
- Original command score: 0.119.
- Selected command score: 0.934 (gain +0.815).
- Original command: (-9.62 mm, 0.780, 0.182) m/s.
- Selected command: (-9.98 mm, 1.080, 0.182) m/s.
- Sustained capture: HT-Point 0/10; HT-Retention 9/10.
- Candidate x_G ranges: vn=1.386, vt=0.461, beta=0.426, dbeta=2.639.

**Sanity gate: PASS.** The gate requires score gain >= 0.05 and at least 2/10 sustained captures.

## Escape-condition panel

Evaluated nominal IDs: 4, 7, 10, 11, 31, 34, 42, 50, 62, 63, 70, 87.
- Short-rollout lock entry: original 12/12; selected 12/12.
- 0/12 original commands violate the pre-contact reference-feasibility limits; their `-1` sentinel scores are excluded from score-gain statistics.
- Comparable entry-to-entry subset: median score gain +0.920; positive gain 12/12.
- Selected score median/range: 0.948 [0.907, 0.989].
- Median within-condition candidate x_G spans: vn=1.593, vt=0.456, beta=0.424, dbeta=3.045.

## Paired perturbed short rollouts

- Selected lock entry: 120/120 trials; all original trials entered by pure-escape panel definition.
- Conditional-on-entry paired score gain: median +0.813; positive gain 118/120.
- Nominal conditions with positive median score shift: 12/12.
- These are entry-truncated rollouts; no post-entry outcome is used.

## Decision

- The frozen selector passes all three sanity checks: nominal-87 regression, score shift across pure-escape conditions, and candidate entry-state diversity.
- This is a training-domain regression check, not independent final performance evidence. The scorer output remains an uncalibrated ranking score rather than a capture probability.
- Freeze the selector and proceed to the independently seeded, multi-speed final comparison.
