# Phase-3 boundary and degeneracy audit

- Development-only height support: -10 to +20 mm.
- Descriptor and scorer are unchanged.
- Every command preserves the task-level approach-speed magnitude.
- The dashed +10 mm location in the figure is the former artificial search boundary, not a physical limit.

## Height sweep

### 1.25 m/s

- -10 mm: feasible/entry=18/18, score max=0.330, fixed-angle score=0.001 (lock_entry).
- -5 mm: feasible/entry=18/18, score max=0.339, fixed-angle score=0.067 (lock_entry).
- +0 mm: feasible/entry=18/18, score max=0.746, fixed-angle score=0.477 (lock_entry).
- +5 mm: feasible/entry=18/18, score max=0.937, fixed-angle score=0.937 (lock_entry).
- +10 mm: feasible/entry=18/18, score max=0.974, fixed-angle score=0.974 (lock_entry).
- +15 mm: feasible/entry=18/18, score max=0.949, fixed-angle score=0.929 (lock_entry).
- +20 mm: feasible/entry=18/18, score max=0.952, fixed-angle score=0.887 (lock_entry).
- Extended-grid selection: dz=+10 mm, pitch=+0 deg, yaw=+0 deg, score=0.974.

### 1.50 m/s

- -10 mm: feasible/entry=12/18, score max=0.089, fixed-angle score=0.000 (lock_entry).
- -5 mm: feasible/entry=12/18, score max=0.275, fixed-angle score=0.005 (lock_entry).
- +0 mm: feasible/entry=12/18, score max=0.913, fixed-angle score=0.913 (lock_entry).
- +5 mm: feasible/entry=12/18, score max=0.890, fixed-angle score=0.890 (lock_entry).
- +10 mm: feasible/entry=12/18, score max=0.986, fixed-angle score=0.986 (lock_entry).
- +15 mm: feasible/entry=12/18, score max=0.955, fixed-angle score=0.955 (lock_entry).
- +20 mm: feasible/entry=12/18, score max=0.954, fixed-angle score=0.880 (lock_entry).
- Extended-grid selection: dz=+10 mm, pitch=+0 deg, yaw=+0 deg, score=0.986.

### 1.75 m/s

- -10 mm: feasible/entry=9/18, score max=0.238, fixed-angle score=0.238 (lock_entry).
- -5 mm: feasible/entry=9/18, score max=0.805, fixed-angle score=0.805 (lock_entry).
- +0 mm: feasible/entry=9/18, score max=0.843, fixed-angle score=0.843 (lock_entry).
- +5 mm: feasible/entry=9/18, score max=0.730, fixed-angle score=0.730 (lock_entry).
- +10 mm: feasible/entry=9/18, score max=0.968, fixed-angle score=0.968 (lock_entry).
- +15 mm: feasible/entry=9/18, score max=0.958, fixed-angle score=0.958 (lock_entry).
- +20 mm: feasible/entry=9/18, score max=0.945, fixed-angle score=0.741 (lock_entry).
- Extended-grid selection: dz=+10 mm, pitch=+0 deg, yaw=+0 deg, score=0.968.

## Decision

- Maximum score gain beyond +10 mm by speed: 1.25: -0.022, 1.50: -0.030, 1.75: -0.010.
- **Support-expansion signal: NO.**
- Keep the original [-10, +10] mm search interval for the independent test: the extended grid still selects +10 mm at every speed.
- Separate paired rigid-hook development trials at +15/+20 mm found no contact-geometry failure, but also no discriminator-based reason to expand the planner support.
