import math
import torch
from electrostatic_models.riemannian import sphere
from electrostatic_models.riemannian.solvers import integrate_ode, integrate_sde
from electrostatic_models.riemannian.spectral import SpectralField, uniform_coefficients


def test_zero_noise_matches_euler_and_uniform_stays_uniform():
    gen = torch.Generator().manual_seed(10)
    x = sphere.uniform(600, gen, dtype=torch.float64)
    grid = torch.linspace(0, 1, 41, dtype=x.dtype)
    zero = lambda points, z: torch.zeros_like(points)
    ode = integrate_ode(zero, x, grid, "euler")
    sde = integrate_sde(zero, zero, x, grid, 0, gen)
    assert torch.equal(ode.paths, sde.paths)
    assert sde.nfe == 40
    brownian = integrate_sde(zero, zero, x, grid, .5, gen)
    assert brownian.nfe == 80
    assert torch.allclose(brownian.samples.norm(dim=1), torch.ones(600, dtype=x.dtype), atol=1e-12)
    assert float(brownian.samples.mean(0).norm()) < .12


def test_spectral_path_sign_and_score():
    p = uniform_coefficients(1)
    q = p.clone()
    q[2] = .6 / math.sqrt(12 * math.pi)
    field = SpectralField(p, q, 1)
    x = sphere.uniform(12, torch.Generator().manual_seed(4), dtype=torch.float64)
    rho, flux, score = field.evaluate(x, .5)
    poleward = sphere.tangent(x, torch.tensor([0., 0., 1.], dtype=x.dtype))
    assert float((flux * poleward).sum(1).mean()) > 0
    assert float((score * poleward).sum(1).mean()) > 0
    direction = sphere.tangent(x, torch.randn_like(x))
    direction = direction / direction.norm(dim=1, keepdim=True)
    eps = 1e-5
    plus = field.density(sphere.expmap(x, eps * direction), .5)
    minus = field.density(sphere.expmap(x, -eps * direction), .5)
    derivative = (plus.log() - minus.log()) / (2 * eps)
    assert torch.allclose(derivative, (score * direction).sum(1), atol=1e-8)
    grid = torch.linspace(0, 1, 11, dtype=x.dtype)
    ode = integrate_ode(field.velocity, x, grid)
    assert ode.nfe == 20 and torch.isfinite(ode.samples).all()
    assert torch.allclose(ode.samples.norm(dim=1), torch.ones(12, dtype=x.dtype), atol=1e-12)


def test_heun_refinement_and_sde_slice_moment():
    p = uniform_coefficients(1)
    q = p.clone()
    q[2] = .5 / math.sqrt(12 * math.pi)
    field = SpectralField(p, q, 1)
    initial = sphere.uniform(1000, torch.Generator().manual_seed(12), dtype=torch.float64)
    grid = torch.linspace(0, 1, 41, dtype=initial.dtype)
    midpoint = integrate_sde(field.velocity, lambda x, z: field.evaluate(x, z)[2],
                             initial, grid, .3, torch.Generator().manual_seed(13))
    observed = midpoint.paths[:, 20, 2].mean()
    # E[x_3] = sqrt(4*pi/3) times the Y_10 coefficient at the chosen slice.
    expected = field.coefficient_path(.5)[0][2] * math.sqrt(4 * math.pi / 3)
    assert abs(float(observed - expected)) < .09
    small = initial[:8]
    reference = integrate_ode(field.velocity, small, torch.linspace(0, 1, 161), "heun")
    coarse_euler = integrate_ode(field.velocity, small, torch.linspace(0, 1, 11), "euler")
    coarse_heun = integrate_ode(field.velocity, small, torch.linspace(0, 1, 11), "heun")
    assert float(sphere.distance(coarse_heun.samples, reference.samples).mean()) < float(
        sphere.distance(coarse_euler.samples, reference.samples).mean())
