import math
import pytest
import torch
from electrostatic_models.riemannian import sphere
from electrostatic_models.riemannian.harmonics import basis, quadrature, heat_smooth
from electrostatic_models.riemannian.spectral import (
    SpectralField, uniform_coefficients, positivity_margin)


def test_sphere_geometry():
    x = sphere.uniform(32, torch.Generator().manual_seed(2), dtype=torch.float64)
    u = sphere.tangent(x, torch.randn_like(x)) * .4
    y = sphere.expmap(x, u)
    assert torch.allclose(y.norm(dim=1), torch.ones(32, dtype=x.dtype), atol=1e-12)
    assert torch.allclose(sphere.logmap(x, y), u, atol=1e-12)
    moved = sphere.parallel_transport(x, y, u)
    assert torch.allclose((moved * y).sum(1), torch.zeros(32, dtype=x.dtype), atol=1e-12)
    assert torch.allclose(moved.norm(dim=1), u.norm(dim=1), atol=1e-12)
    with pytest.raises(ValueError, match="antipodal"):
        sphere.logmap(x[:1], -x[:1])


def test_harmonics_quadrature_and_degree_one():
    x, w = quadrature(3)
    y = basis(x, 3)
    gram = y.T @ (w[:, None] * y)
    assert torch.allclose(gram, torch.eye(16, dtype=x.dtype), atol=1e-12)
    assert torch.allclose(y[:, 0], torch.full_like(y[:, 0], 1 / math.sqrt(4 * math.pi)))
    assert torch.allclose(y[:, 2], math.sqrt(3 / (4 * math.pi)) * x[:, 2], atol=1e-12)
    smooth = heat_smooth(torch.ones(16, dtype=x.dtype), .1)
    assert smooth[0] == 1 and torch.allclose(smooth[1:4], torch.full((3,), math.exp(-.2), dtype=x.dtype))
    high_x, high_w = quadrature(8)
    high_y = basis(high_x, 8)
    assert torch.allclose(high_y.T @ (high_w[:, None] * high_y),
                          torch.eye(81, dtype=high_x.dtype), atol=1e-10)


def test_uniform_and_single_harmonic_field():
    p = uniform_coefficients(1)
    q = p.clone()
    x = sphere.uniform(16, torch.Generator().manual_seed(3), dtype=torch.float64)
    field = SpectralField(p, q, 1.0)
    rho, flux, score = field.evaluate(x, .5)
    assert torch.allclose(rho, torch.full_like(rho, 1 / (4 * math.pi)), atol=1e-13)
    assert torch.allclose(flux, torch.zeros_like(flux), atol=1e-13)
    assert torch.allclose(score, torch.zeros_like(score), atol=1e-13)
    assert positivity_margin(q) > 0
    a = .5
    q[2] = a / (math.sqrt(12 * math.pi))  # q=(1+a*x_3)/(4*pi)
    field = SpectralField(p, q, 1.0)
    assert torch.allclose(field.coefficient_path(0)[0], p)
    assert torch.allclose(field.coefficient_path(1)[0], q)
    assert positivity_margin(q) > 0
    rho, flux, score = field.evaluate(x, .6)
    assert torch.all(rho > 0)
    assert torch.allclose((flux * x).sum(1), torch.zeros_like(rho), atol=1e-13)
    assert torch.allclose((score * x).sum(1), torch.zeros_like(rho), atol=1e-13)
    sampled = field.sample_density(50, 1.0, torch.Generator().manual_seed(4))
    assert sampled.shape == (50, 3)


def test_potential_sign_large_distance_and_invalid_density():
    p = uniform_coefficients(2)
    q = p.clone()
    q[2] = .3 / math.sqrt(12 * math.pi)
    field = SpectralField(p, q, 1000.0)
    x = torch.tensor([[1., 0., 0.], [0., 0., 1.]], dtype=torch.float64,
                     requires_grad=True)
    z = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    phi = field.potential(x, z)
    ambient, vertical = torch.autograd.grad(phi.sum(), (x, z))
    rho, flux, _ = field.evaluate(x.detach(), z.detach())
    assert torch.allclose(-sphere.tangent(x, ambient), flux, atol=1e-12)
    assert torch.allclose(-vertical, rho.sum(), atol=1e-12)
    assert torch.isfinite(field.coefficient_path(500)[0]).all()
    q[2] = 2.0
    invalid = SpectralField(p, q, 1.0)
    with pytest.raises(ValueError, match="nonpositive"):
        invalid.evaluate(torch.tensor([[0., 0., -1.]], dtype=torch.float64), 1.0)
