# Phase-3 selector degeneracy audit

- Development perturbations: the eight paired training perturbations.
- Per-trial HT-Retention selection uses the frozen candidate grid, rigid-hook entry rollout, and frozen multispeed scorer.
- Outcome comparisons use the common post-contact completion policy.
- HT-Offset fixes dz=+10 mm, pitch=0 deg, yaw=0 deg at the same task speed.

## Selection distribution

- 1.25 m/s: fixed +10 mm command selected 7/8; unique commands=2; commands={(10, 0, 0): 7, (5, 0, 0): 1}.
- 1.50 m/s: fixed +10 mm command selected 8/8; unique commands=1; commands={(10, 0, 0): 8}.
- 1.75 m/s: fixed +10 mm command selected 8/8; unique commands=1; commands={(10, 0, 0): 8}.

## Rigid-hook development outcomes

### 1.25 m/s

- HT-Point: N/E/S=0/7/1, hook-hook first contact=8/8, max penetration median/max=5.93/10.00 mm.
- HT-Offset: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.89/9.91 mm.
- HT-Offset-15: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.86/9.86 mm.
- HT-Offset-20: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.84/9.86 mm.
- HT-Retention: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.89/9.91 mm.

### 1.50 m/s

- HT-Point: N/E/S=0/1/7, hook-hook first contact=8/8, max penetration median/max=9.64/9.68 mm.
- HT-Offset: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.82/9.82 mm.
- HT-Offset-15: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.78/9.79 mm.
- HT-Offset-20: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.75/9.75 mm.
- HT-Retention: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.82/9.82 mm.

### 1.75 m/s

- HT-Point: N/E/S=0/1/7, hook-hook first contact=8/8, max penetration median/max=9.28/9.98 mm.
- HT-Offset: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.42/9.43 mm.
- HT-Offset-15: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.39/9.40 mm.
- HT-Offset-20: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.36/9.37 mm.
- HT-Retention: N/E/S=0/0/8, hook-hook first contact=8/8, max penetration median/max=9.42/9.43 mm.

## Degeneracy decision

- HT-Retention equals the fixed HT-Offset command in 23/24 paired development cases.
- Paired sustained outcomes (HT-Offset, HT-Retention): 00=0, 01=0, 10=0, 11=24.
- **Decision: HT-Offset is mandatory in the final main comparison.**
- The present development evidence does not support claiming that online retention-aware selection outperforms the fixed +10 mm rule. That question is deferred to the untouched independent dataset.
- Recommended final main methods: COM+Offset, HT-Point, HT-Offset, and HT-Retention; raw COM remains a supplementary reference.
- This is a development audit, not independent final evidence. Its role is to decide whether HT-Offset must be retained as a strong baseline.
