import math
import pytest
import torch
from electrostatic_models.riemannian import sphere, simplex
from electrostatic_models.riemannian.metrics import SphereMetrics
from electrostatic_models.riemannian.models import SphereFieldNet, normalized_field
from electrostatic_models.riemannian.distributions import sample_vmf, vmf_density, vmf_coefficients
from electrostatic_models.riemannian.earth_data import read_earth, split_earth


def test_vmf_and_model_forward_backward():
    gen = torch.Generator().manual_seed(5)
    mu = torch.tensor([0., 0., 1.], dtype=torch.float64)
    x = sample_vmf(1000, mu, 4, gen)
    assert float(x[:, 2].mean()) > .6
    assert torch.allclose(x.norm(dim=1), torch.ones(1000, dtype=x.dtype), atol=1e-12)
    assert bool((vmf_density(x, mu, 4) > 0).all())
    assert math.isfinite(float(vmf_density(x[:1], mu, 1e-9)[0]))
    assert torch.isfinite(sample_vmf(4, mu, 1e-9, gen)).all()
    assert vmf_coefficients(mu, 0, 2)[0].item() == pytest.approx(1 / math.sqrt(4 * math.pi))
    model = SphereFieldNet(1, width=16).double()
    flux, rho = model(x[:12], .5)
    target, vertical = normalized_field(flux, rho)
    loss = target.square().mean() + vertical.square().mean()
    loss.backward()
    assert bool((rho > 0).all())
    assert torch.allclose((flux * x[:12]).sum(1), torch.zeros(12, dtype=x.dtype), atol=1e-12)
    assert torch.isfinite(model.own_score(x[:12], .5)).all()


def test_spherical_metrics_and_earth_loading(tmp_path):
    points = torch.eye(3, dtype=torch.float64)
    metric = SphereMetrics(points, 3)
    same = metric.evaluate(points)
    assert same["MMD2"] == pytest.approx(0, abs=1e-12)
    assert same["W1"] == pytest.approx(0, abs=1e-12)
    assert same["Coverage"] == 1
    opposite = metric.evaluate(-points)
    assert opposite["W1"] > 1
    off_sphere = metric.evaluate(points * 2)
    assert off_sphere["invalid"] == 1 and math.isnan(off_sphere["MMD2"])
    path = tmp_path / "earth.csv"
    path.write_text("LATITUDE,LONGITUDE\n0,0\n90,0\n0,90\n" * 10)
    with pytest.raises(ValueError):
        read_earth(path)
    path.write_text("LATITUDE,LONGITUDE\n" + "0,0\n" * 10 + "90,0\n" * 10 + "0,90\n" * 10)
    earth, meta = read_earth(path)
    assert len(earth) == meta["count"] == 30
    path.write_text("0,0\n" * 10 + "90,0\n" * 10 + "0,90\n" * 10)
    assert len(read_earth(path)[0]) == 30
    split = split_earth(earth)
    assert [len(split[k]) for k in ("train", "val", "test")] == [24, 3, 3]


def test_simplex_interior_isometry_and_guards():
    p = torch.tensor([.2, .3, .5], dtype=torch.float64)
    q = torch.tensor([.25, .35, .4], dtype=torch.float64)
    u = torch.tensor([.01, -.02, .01], dtype=torch.float64)
    assert torch.allclose(simplex.from_sphere(simplex.to_sphere(p)), p)
    assert torch.allclose(simplex.expmap(p, simplex.logmap(p, q)), q, atol=1e-12)
    assert simplex.inner(p, u, u) == pytest.approx(float((u / p.sqrt()).square().sum()))
    with pytest.raises(ValueError):
        simplex.to_sphere(torch.tensor([1., 0.]))
