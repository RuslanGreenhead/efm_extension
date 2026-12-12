"""Uniform and von Mises-Fisher laws on the unit sphere."""
import math
import torch
from .harmonics import basis, quadrature
from .sphere import normalize, tangent, uniform


def vmf_density(x: torch.Tensor, mu: torch.Tensor, kappa: float) -> torch.Tensor:
    if kappa < 0:
        raise ValueError("kappa must be nonnegative")
    if kappa == 0:
        return x.new_full(x.shape[:-1], 1 / (4 * math.pi))
    mu = normalize(mu)
    if kappa < 1e-4:
        log_c = -math.log(4 * math.pi) - kappa * kappa / 6 + kappa ** 4 / 180
    else:
        log_sinh = kappa + math.log1p(-math.exp(-2 * kappa)) - math.log(2)
        log_c = math.log(kappa) - math.log(4 * math.pi) - log_sinh
    return torch.exp(log_c + kappa * (x * mu).sum(dim=-1))


def sample_vmf(n: int, mu: torch.Tensor, kappa: float,
               gen: torch.Generator) -> torch.Tensor:
    if kappa < 0:
        raise ValueError("kappa must be nonnegative")
    mu = normalize(mu)
    if kappa == 0:
        return uniform(n, gen, mu.device, mu.dtype)
    u = torch.rand(n, generator=gen, device=mu.device, dtype=mu.dtype).clamp_min(1e-15)
    if kappa < 1e-4:
        w = -1 + torch.log1p(u * math.expm1(2 * kappa)) / kappa
    else:
        w = 1 + torch.log(u + (1 - u) * math.exp(-2 * kappa)) / kappa
    phi = 2 * math.pi * torch.rand(n, generator=gen, device=mu.device, dtype=mu.dtype)
    anchor = torch.zeros_like(mu)
    anchor[int(mu.abs().argmin())] = 1
    e1 = normalize(tangent(mu, anchor))
    e2 = torch.linalg.cross(mu, e1)
    radius = (1 - w.square()).clamp_min(0).sqrt()
    return normalize(w[:, None] * mu + radius[:, None] *
                     (phi.cos()[:, None] * e1 + phi.sin()[:, None] * e2))


def vmf_coefficients(mu: torch.Tensor, kappa: float, lmax: int) -> torch.Tensor:
    """Area-quadrature fit, distinct from nominal vMF at finite degree."""
    x, weights = quadrature(lmax, mu.device, mu.dtype)
    coeff = basis(x, lmax).T @ (weights * vmf_density(x, mu, kappa))
    coeff[0] = 1 / math.sqrt(4 * math.pi)
    return coeff
