import torch
from electrostatic_models.riemannian.batch_field import SphereBatchField
from electrostatic_models.riemannian.harmonics import coefficients, heat_smooth
from electrostatic_models.riemannian.spectral import SpectralField, uniform_coefficients
from electrostatic_models.riemannian.sphere import uniform


def test_batch_kernel_matches_spectral_field():
    rng = torch.Generator().manual_seed(21)
    source, target = uniform(19, rng, dtype=torch.float64), uniform(23, rng, dtype=torch.float64)
    query = uniform(7, rng, dtype=torch.float64)
    degree, tau, L = 6, 0.15, 1.0
    spectral = SpectralField(
        heat_smooth(coefficients(source, degree), tau),
        heat_smooth(coefficients(target, degree), tau), L)
    batch = SphereBatchField(degree, tau, L)
    for z in (0.15, 0.5, 0.85):
        for a, b in zip(batch.evaluate(query, z, source, target),
                        spectral.evaluate(query, z)):
            torch.testing.assert_close(a, b, atol=5e-8, rtol=5e-7)


def test_uniform_source_and_batch_target():
    rng = torch.Generator().manual_seed(22)
    target, query = uniform(32, rng, dtype=torch.float64), uniform(11, rng, dtype=torch.float64)
    degree, tau = 8, 0.1
    spectral = SpectralField(uniform_coefficients(degree),
                             heat_smooth(coefficients(target, degree), tau), 1.0)
    batch = SphereBatchField(degree, tau, 1.0)
    for a, b in zip(batch.evaluate(query, 0.6, None, target),
                    spectral.evaluate(query, 0.6)):
        torch.testing.assert_close(a, b, atol=5e-8, rtol=5e-7)


def test_distinct_plate_smoothing_at_high_degree():
    rng = torch.Generator().manual_seed(23)
    source = uniform(24, rng, dtype=torch.float64)
    target = uniform(29, rng, dtype=torch.float64)
    query = uniform(5, rng, dtype=torch.float64)
    degree = 48
    spectral = SpectralField(
        heat_smooth(coefficients(source, degree), 0.015),
        heat_smooth(coefficients(target, degree), 0.01), 1.0)
    batch = SphereBatchField(degree, 0.01, 1.0, source_tau=0.015)
    for a, b in zip(batch.evaluate(query, 0.4, source, target),
                    spectral.evaluate(query, 0.4)):
        torch.testing.assert_close(a, b, atol=5e-8, rtol=5e-7)
