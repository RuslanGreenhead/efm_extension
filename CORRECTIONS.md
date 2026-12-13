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
| Metrics | Biased RBF MMD² at fixed median reference bandwidth and exact empirical W1; radius Coverage added after the executed handoff |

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
5. The supplied executed Colab notebook is retained, including its progress
   bars, stochastic trajectory plots, three diagnostic cells and all output
   objects. Its displayed tables predate EFM L=3 and Coverage. The new rows
   appear only after rerunning in Colab.
6. EFM's source is now a parameter with Gaussian as its unchanged default.
   New two-moons and two-to-four-Gaussian tasks use distinct checkpoint keys.
   The Swiss-roll L=3 run is additive; the original five configurations and
   their validation/solver conventions are unchanged.
7. Coverage follows the Earth S² `MGM_2` radius-coverage convention, using
   Euclidean distance in 2D. Its radius is the median nearest-other-real-point
   distance in the fixed evaluation reference. It reports the fraction of
   target reference points whose nearest generated point is within that radius.
8. Each checkpoint key now writes separate `last` (resumable optimizer/RNG)
   and `best_mmd` (selected weights) files. A matching legacy single-file
   checkpoint can be imported from the former local or Drive directory.
   Commit differences are printed because the unchanged baseline architecture
   remains compatible; the version/profile-based key is still checked.

The executed v3.1 Swiss-roll endpoint row (seed 2026) reported MMD² of
0.0003, 0.0006, 0.0008, 0.0005 and 0.0009 for PFGM, PFGM++ D=8, D=32,
EFM L=6 and L=30 respectively; all invalid fractions were zero. Empirical
W1 was 0.0940, 0.0945, 0.1011, 0.1455 and 0.1940. These figures are
not reproduced package measurements. Its hybrid SDE worsened endpoint W1
as g increased in that one run; this is an observation, not a general claim.

## Local validation (12 December 2026)

- Eight numerical and fixed-seed v3.1 equivalence tests passed on CPU.
- `smoke_check.py` completed two optimizer updates for all five methods on
  both targets, then sampled, evaluated metrics, reloaded model weights, and
  exercised direct-flux and learned-drift SDE branches.
- The new notebook's smoke profile completed all five Swiss-roll configurations,
  endpoint and prior diagnostics, plots, and both optional SDE experiments.
  A second pass loaded all five checkpoints and skipped completed updates.
- No full research-mode training or Colab GPU run was launched. Smoke scores
  are pipeline measurements and must not be interpreted as convergence.

## Extension smoke validation (12 December 2026)

- The executed replacement notebook's twelve nonempty output arrays were
  preserved exactly, and every current code cell compiled.
- CPU smoke mode completed EFM L=3, both new transfer tasks, ODE and SDE
  sampling, Coverage, source-component assignment and 3D figures.
- `last` and `best_mmd` files were written for new tasks. A second smoke pass
  resumed all eight configurations without optimizer updates; five older
  single-file smoke checkpoints were migrated to the new layout.

## Revised toy experiment (13 December 2026)

- Shared baseline specifications are PFGM, PFGM++ D=2/32 and EFM L=3/6/30
  for both targets. Research EFM training now lasts 30k updates. The notebook
  can resume unchanged 20k-profile checkpoints using their optimizer and RNG
  states; it selects the best validation-MMD² state after training.
- The two-moons source arcs were shifted apart by 0.3 each. Its checkpoint
  and result names changed so old geometry is never silently reused.
- Hybrid SDE endpoint plots now use the full evaluation sample count while
  keeping the previous fixed 512-sample metric subset. The restored direct-flux
  views show broad Cauchy-tailed slice laws; they are not P-to-Q endpoints.
- All twelve original executed output arrays remain historical and unchanged.
  CPU smoke mode executed every revised notebook cell, including the new
  noise-only moons ablation and colored Gaussian trajectories. Eighteen tests
  and the package smoke check passed. No research training was run.
