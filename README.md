# Electrostatic toy generative models

Small PyTorch experiments compare PFGM, PFGM++ and Electrostatic Field Matching
(EFM) from a 2D Gaussian source to Swiss roll and an eight-component Gaussian
mixture. The six configurations are PFGM, PFGM++ with D=2 and 32, and EFM
with L=3, 6 and 30.
Two separate EFM transfer studies add two moons → Swiss roll and two Gaussians
→ four Gaussians. The proposed extension is optional stochastic
EFM sampling using the analytical electrostatic score, without another network.

The [Colab notebook](https://colab.research.google.com/github/RuslanGreenhead/efm_extension/blob/main/notebooks/01_toy_experiments.ipynb)
clones the repository, installs it in editable mode, and contains the actual
optimizer, training loops, checkpoint selection, experiments and plots. Select
a GPU runtime. You can also copy the notebook into your own Colab; its first
cell clones this repository into `/content/efm_extension`. Start with
`RUN_MODE="smoke"`, then set `RUN_MODE="research"`
after checking the pipeline. In Colab, the notebook mounts Drive and writes
`best_mmd` and `last` checkpoints to
`MyDrive/Skoltech/Stochastic_Methods/EFM_and_extensions/checkpoints/`.
The `last` file resumes training; the selected `best_mmd` weights are loaded
for evaluation. Run or skip the separate SDE cells as desired. Start with
Swiss roll and one seed before adding the mixture and more seeds.
The research profile can resume unchanged models from the former 20k profile's
`last` checkpoints. The separated-moons source has a new checkpoint and result
name because its geometry changed; it must be trained afresh.

Local validation:

```bash
python -m pip install -e ".[test]"
pytest -q
python smoke_check.py
```

Imports never start training. Research settings are 10k PFGM, 15k PFGM++,
30k EFM updates per configuration, batch 512, 2048 training charges per plate
and 400 ODE steps. These budgets do not establish convergence. The package's
full research mode has not been run.
The D=2 PFGM++ perturbation has heavier tails and infinite second moment;
monitor loss and invalid samples when running that new configuration.

## Formulation and limits

PFGM learns the negative normalized Coulomb field from Q at z=0, then
integrates downward from a far-field Cauchy prior. PFGM++ draws
`epsilon=sqrt(D) N_2/||N_D||`, trains on `x=y+sigma epsilon` to predict
`epsilon`, and integrates `dx/dsigma` with `sigma=r/sqrt(D)`. EFM learns the
normalized field of +P at z=0 and -Q at z=L and integrates
`dx/dz=E_x/E_z`; normalization cancels in this ratio.

Inside the open slab, `E_z>0` and `rho_z=E_z` is a probability density.
For 2D data, `rho_z=0.5(P*K_z)+0.5(Q*K_(L-z))`, where
`K_h(x)=h/[2pi(||x||²+h²)^(3/2)]`. Its empirical score is
`grad_x log(E_z)`. A controlled SDE uses direct-bank drift `v=E_x/E_z`,
score correction `g² score/2`, and diffusion `g`. With an interior flux
initial law, its continuous one-time flux marginals agree under suitable
regularity; Euler-Maruyama is approximate. An exploratory hybrid substitutes
the learned EFM direction ratio for the drift while using the same bank
score. No marginal-preservation theorem applies to that hybrid.

Flux paths generally have boundary laws different from P and Q. The Gaussian
source is outside the compact-support setting of the paper's transport
theorem; forward-only truncated integration is a practical approximation.
The hybrid accesses target charges at inference and costs
`O(samples × charges × steps)`. Cauchy flux tails make population W1
unsuitable for the controlled flux study.

Endpoint evaluation reports biased nonnegative fixed-bandwidth RBF MMD²,
equal-size exact empirical W1, and radius Coverage: the fraction of target
points within a fixed median real-data nearest-neighbor radius of a generated
point. The radius is computed from the target reference and stored with metrics.
It also reports an independent real-versus-real baseline,
invalid fractions, and solver stabilization diagnostics. Standard Matplotlib
plots mark actual 3D destinations in black, except the labeled two-to-four
Gaussian transfer, whose upper and lower paths and destinations are red and blue.

[Corrections and equivalence notes](CORRECTIONS.md) explain the versioned
checkpoint break from the executed v3.1 notebook. That local notebook has one
Swiss-roll research run; its results are historical and do not validate this
refactor's convergence. The local project notes, old notebook, paper PDF,
original PFGM notebook, checkpoints and results stay outside Git. The executed
Colab outputs are preserved as historical results; rerun for the new studies.
The new transfer SDE uses a fixed 512-charge bank for the analytical score,
so it accesses target samples at inference. The Gaussian source component
labels allow an upper-to-upper endpoint diagnostic, which is not a transport
guarantee. Review
redistribution rights before adding reference material. Capacitor geometry,
manifold EFM and image super-resolution are future work.

Scientific sources: [EFM](https://proceedings.mlr.press/v267/kolesov25a.html),
[PFGM](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6ad68a54eaa8f9bf6ac698b02ec05048-Abstract-Conference.html),
[PFGM++](https://proceedings.mlr.press/v202/xu23m.html).
