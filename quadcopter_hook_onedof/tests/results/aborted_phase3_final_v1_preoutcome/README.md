# Aborted Phase-3 final protocol v1

- Protocol hash: `c0aa0e0a1470a8aea116ecc83ffe35f5834d6a758f66f9a977c055e69870bd70`.
- Status: aborted before the first final outcome row was produced or inspected.
- Completed before abort: 120/120 rigid-hook candidate-selection trials.
- Saved outcome rows: 0/480.
- Reason: the common post-contact policy extended `pos_ref` for COM+Offset but
  did not extend the derived `hook_pos_ref` array used by the secondary metric
  logger. The first COM+Offset outcome therefore stopped with an index error in
  the redundant metric simulation after the physical reference simulation.
- Resolution: archive every v1 artifact, synchronize the derived hook reference
  without changing the controlled position/velocity/acceleration reference,
  add a regression test, and restart as v2 with an entirely new seed list.
- No scorer, candidate grid, rollout horizon, selection rule, controller gain,
  capture criterion, fixed offset, or post-contact controlled reference was
  changed in response to v1 selections. The v1 selections were not summarized
  or used to modify the method.
