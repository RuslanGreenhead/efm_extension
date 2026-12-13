import math
import pytest
import torch
from electrostatic_models.data import ToyData
from electrostatic_models.fields import Capacitor, coulomb, lift, student_noise, unit
from electrostatic_models.metrics import Metrics
from electrostatic_models.solvers import integrate_direction, z_grid
from electrostatic_models.efm import integrate_sde, queries, training_batch, sample
from electrostatic_models.utils import generator


def test_field_signs_score_and_ratio():
    p = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    cap = Capacitor(p, p, 6.0)
    u = lift(p, 3.0)
    field = cap.field(u)
    assert field[0, 2] > 0 and torch.allclose(field[0, :2], torch.zeros(2, dtype=p.dtype))
    assert (-coulomb(lift(p, 1.0), lift(p, 0.0)))[0, 2] < 0
    x = torch.tensor([[0.2, -0.3], [1.1, 0.4]], dtype=torch.float64, requires_grad=True)
    ex, ez, score = cap.flux_score(x, 2.0)
    assert (ez > 0).all()
    assert torch.allclose(torch.autograd.grad(ez.log().sum(), x)[0], score, rtol=1e-10, atol=1e-10)
    direction = unit(torch.cat((ex, ez), 1))
    assert torch.allclose(direction[:, :2] / direction[:, 2:], ex / ez)


def test_student_scaling_and_seed():
    for D in (2, 8, 32):
        a = student_noise(5, D, generator(4), "cpu")
        g = generator(4)
        expected = math.sqrt(D) * torch.randn(5, 2, generator=g) / (
            torch.randn(5, D, generator=g).norm(dim=1, keepdim=True))
        assert torch.equal(a, expected)
        assert torch.equal(a, student_noise(5, D, generator(4), "cpu"))


def test_constant_field_and_zero_noise():
    x0 = torch.tensor([[0.2, -0.1], [0.0, 0.0]])
    grid = z_grid(0.1, 1.1, 10, device=x0.device)
    def field(u):
        return torch.tensor([1.0, -2.0, 2.0]).expand_as(u)
    result = integrate_direction(field, x0, grid, 1)
    assert torch.allclose(result.samples, x0 + torch.tensor([0.5, -1.0]), atol=1e-6)
    p = torch.tensor([[0.0, 0.0], [0.5, -0.5]])
    cap = Capacitor(p, p, 6.0)
    grid = z_grid(0.15, 5.85, 12)
    x = cap.sample_flux(12, 0.15, generator(5))
    ode = integrate_direction(cap.field, x, grid, 1, "euler", direct=True)
    sde = integrate_sde(cap, x, grid, 0.0)
    assert torch.allclose(ode.paths, sde.paths, rtol=3e-4, atol=1e-4)
    assert torch.isfinite(integrate_sde(cap, x, grid, 0.25).samples).all()


def test_metrics_and_invalid_policy():
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    metric = Metrics(points, n=2)
    assert metric.w1(points, points.flip(0)) == 0.0
    assert abs(metric.w1(points, points + torch.tensor([0.0, 2.0])) - 2.0) < 1e-6
    assert metric.mmd(points, points) < 1e-6
    assert metric.coverage_radius == 1.0
    assert metric.evaluate(points)["Coverage"] == 1.0
    far = points + torch.tensor([5.0, 0.0])
    assert metric.evaluate(far)["Coverage"] == 0.0
    bad = points.clone()
    bad[0, 0] = float("nan")
    assert math.isnan(metric.evaluate(bad)["MMD2"])
    assert math.isnan(metric.evaluate(bad)["Coverage"])
    assert metric.evaluate(bad)["invalid"] == 0.5
    with pytest.raises(ValueError):
        metric.evaluate(points[:1])


def test_data_shapes_and_grid_validation():
    data = ToyData()
    for name in ("gaussian", "swiss_roll", "gaussian_mixture", "two_moons",
                 "two_gaussians", "four_gaussians"):
        assert torch.isfinite(data.sample(name, 8, generator(1))).all()
    points, labels = data.sample_two_gaussians(200, generator(12))
    assert (labels == 0).any() and (labels == 1).any()
    assert torch.allclose(points[labels == 0].mean(0), data.two_centers[0], atol=.1)
    assert torch.allclose(points[labels == 1].mean(0), data.two_centers[1], atol=.1)
    with pytest.raises(ValueError):
        z_grid(0, 1, 2, "unknown")


def test_transfer_efm_batch_and_sampler():
    data = ToyData()
    args, field = training_batch(data, "swiss_roll", 12, 3.0, 24,
                                 generator(8), source="two_moons")
    assert args[0].shape == (12, 3) and field.shape == (12, 3)
    assert torch.isfinite(field).all() and (field[:, 2] > 0).all()
    assert torch.equal(queries(data, "swiss_roll", 12, 3.0, "mixed", generator(9)),
                       queries(data, "swiss_roll", 12, 3.0, "mixed", generator(9),
                               source="gaussian"))
    class Vertical(torch.nn.Module):
        def forward(self, u):
            return torch.tensor([0., 0., 1.]).expand_as(u)
    start = data.sample("two_gaussians", 12, generator(10))
    result = sample(Vertical(), data, 12, generator(11), 6.0, 8,
                    initial=start, source="two_gaussians")
    assert torch.allclose(result.samples, start)
