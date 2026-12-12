# Electrostatic toy generative models

Small PyTorch experiments compare PFGM, PFGM++ and Electrostatic Field Matching
(EFM) from a 2D Gaussian source to Swiss roll and an eight-component Gaussian
mixture. The five configurations are PFGM, PFGM++ with D=8 and 32, and EFM
with plate distance L=6 and 30. The proposed extension is optional stochastic
EFM sampling using the analytical electrostatic score, without another network.

The [Colab notebook](https://colab.research.google.com/github/RuslanGreenhead/efm_extension/blob/main/notebooks/01_toy_experiments.ipynb)
clones the repository, installs it in editable mode, and contains the actual
optimizer, training loops, checkpoint selection, experiments and plots. Select
a GPU runtime. You can also copy the notebook into your own Colab; its first
cell clones this repository into `/content/efm_extension`. Start with
`RUN_MODE="smoke"`, then set `RUN_MODE="research"`
after checking the pipeline. Set `USE_DRIVE=True` to save checkpoints and
results to Google Drive. Stochastic studies are off by default. Start with
Swiss roll and one seed before adding the mixture and more seeds.

Local validation:

```bash
python -m pip install -e ".[test]"
pytest -q
python smoke_check.py
```

Imports never start training. Research settings are 10k PFGM, 15k PFGM++,
20k EFM updates per configuration, batch 512, 2048 training charges per plate
and 400 ODE steps. These budgets do not establish convergence. The package's
full research mode has not been run.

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
equal-size exact empirical W1, an independent real-versus-real baseline,
invalid fractions, and solver stabilization diagnostics. Standard Matplotlib
plots mark actual 3D destinations in black.

[Corrections and equivalence notes](CORRECTIONS.md) explain the versioned
checkpoint break from the executed v3.1 notebook. That local notebook has one
Swiss-roll research run; its results are historical and do not validate this
refactor's convergence. The local project notes, old notebook, paper PDF,
original PFGM notebook, checkpoints and results stay outside Git. Review
redistribution rights before adding reference material. Capacitor geometry,
manifold EFM and image super-resolution are future work.

Scientific sources: [EFM](https://proceedings.mlr.press/v267/kolesov25a.html),
[PFGM](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6ad68a54eaa8f9bf6ac698b02ec05048-Abstract-Conference.html),
[PFGM++](https://proceedings.mlr.press/v202/xu23m.html).
