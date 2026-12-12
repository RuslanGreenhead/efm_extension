# Verification and v3.1 compatibility

The source of comparison is the local executed `1_EFM_toy.ipynb` (revision
3.1) and its extracted package. It contains one Swiss-roll seed (2026), five
deterministic configurations and both optional SDE constructions. Those
outputs are historical notebook measurements.

| Convention | v3.1 and current implementation |
| --- | --- |
| PFGM | Negative unit Coulomb field from Q at z=0; 25% local Gaussian or Cauchy query perturbation; far-field Cauchy prior at z=10 |
| PFGM++ | `sqrt(D) N2 / norm(ND)`, `x=y+sigma epsilon`, regression to epsilon, reverse sigma ODE from 10 to .002 |
| EFM | Unit field of +P at 0 and -Q at L; mixed interior queries, positive vertical output, .005 training-only softening, .03 plate truncation |
| Grids | Geometric PFGM/PFGM++ reverse grids, cosine EFM grid, Heun default |
| Selection | Best fixed-validation MMD²; LR scheduling on validation regression loss |
| Metrics | Biased RBF MMD² at fixed median reference bandwidth and exact empirical W1 |

Corrections and compatibility boundaries:

1. v3.1 drew an unused Gaussian P bank on every PFGM training batch. Removing
   it saves work but changes subsequent seeded RNG draws. New checkpoints use
   `v4-explicit-device` and do not silently resume old optimizer states.
   Model weights remain architecture-compatible at matching width/query mode.
2. Device, data, RNG and profile are explicit rather than bound at import.
   Query formulas, coordinate features and output parameterizations are
   unchanged.
3. Invalid solver choices and short metric clouds now raise errors. Previously
   an unknown PFGM++ method silently used Euler and metrics silently reduced
   sample size. Invalid generated points are never dropped: metrics are NaN
   and the invalid fraction is reported.
4. The SDE grid is checked to be increasing and strictly inside the slab.
   Direct-flux drift and analytical score use the same empirical bank. The
   learned-drift hybrid has no flux-marginal theorem.

The executed v3.1 Swiss-roll endpoint row (seed 2026) reported MMD² of
0.0003, 0.0006, 0.0008, 0.0005 and 0.0009 for PFGM, PFGM++ D=8, D=32,
EFM L=6 and L=30 respectively; all invalid fractions were zero. Empirical
W1 was 0.0940, 0.0945, 0.1011, 0.1455 and 0.1940. These figures are
not reproduced package measurements. Its hybrid SDE worsened endpoint W1
as g increased in that one run; this is an observation, not a general claim.

## Local validation (12 December 2026)

- Seven numerical and fixed-seed v3.1 equivalence tests passed on CPU.
- `smoke_check.py` completed two optimizer updates for all five methods on
  both targets, then sampled, evaluated metrics, reloaded model weights, and
  exercised direct-flux and learned-drift SDE branches.
- The new notebook's smoke profile completed all five Swiss-roll configurations,
  endpoint and prior diagnostics, plots, and both optional SDE experiments.
  A second pass loaded all five checkpoints and skipped completed updates.
- No full research-mode training or Colab GPU run was launched. Smoke scores
  are pipeline measurements and must not be interpreted as convergence.
