"""Real orthonormal spherical harmonics without polar angle division."""
import math
import numpy as np
import torch


def degrees(lmax: int) -> torch.Tensor:
    return torch.tensor([l for l in range(lmax + 1) for _ in range(2 * l + 1)])


def basis(x: torch.Tensor, lmax: int) -> torch.Tensor:
    """Y_lm in degree order, m=-l,...,l, with sphere area normalization."""
    if lmax < 0 or x.shape[-1] != 3:
        raise ValueError("expected nonnegative degree and (...,3) points")
    xx, yy, zz = x.unbind(-1)
    by_degree = [[None] * (2 * l + 1) for l in range(lmax + 1)]
    real, imag = torch.ones_like(xx), torch.zeros_like(xx)
    for m in range(lmax + 1):
        if m:
            real, imag = real * xx - imag * yy, real * yy + imag * xx
        log_base = (0.5 * math.log((2 * m + 1) / (4 * math.pi))
                    + 0.5 * math.lgamma(2 * m + 1)
                    - m * math.log(2) - math.lgamma(m + 1))
        prev2 = ((-1) ** m * math.exp(log_base)) * torch.ones_like(zz)
        for l in range(m, lmax + 1):
            if l == m:
                value = prev2
            elif l == m + 1:
                value = math.sqrt(2 * m + 3) * zz * prev2
                prev1 = value
            else:
                a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                b = math.sqrt((2 * l + 1) * ((l - 1) ** 2 - m * m)
                              / ((2 * l - 3) * (l * l - m * m)))
                value = a * zz * prev1 - b * prev2
                prev2, prev1 = prev1, value
            if m == 0:
                by_degree[l][l] = value
            else:
                by_degree[l][l - m] = math.sqrt(2) * value * imag
                by_degree[l][l + m] = math.sqrt(2) * value * real
    return torch.stack([item for row in by_degree for item in row], dim=-1)


def coefficients(samples: torch.Tensor, lmax: int) -> torch.Tensor:
    result = basis(samples, lmax).mean(dim=0)
    result[0] = 1 / math.sqrt(4 * math.pi)
    return result


def heat_smooth(coeff: torch.Tensor, tau: float) -> torch.Tensor:
    if tau < 0:
        raise ValueError("heat time must be nonnegative")
    lmax = math.isqrt(len(coeff)) - 1
    if (lmax + 1) ** 2 != len(coeff):
        raise ValueError("coefficient count must be a complete degree expansion")
    l = degrees(lmax).to(coeff.device)
    result = coeff * torch.exp(-tau * l * (l + 1))
    result[0] = coeff[0]
    return result


def quadrature(lmax: int, device: torch.device | str = "cpu",
               dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre in cos(theta), uniform longitude; weights sum to 4pi."""
    from numpy.polynomial.legendre import leggauss
    n_lat, n_lon = max(2 * lmax + 8, 24), max(4 * lmax + 16, 48)
    z, w = leggauss(n_lat)
    phi = np.arange(n_lon) * 2 * math.pi / n_lon
    zz, pp = np.meshgrid(z, phi, indexing="ij")
    radius = np.sqrt(1 - zz * zz)
    points = np.stack((radius * np.cos(pp), radius * np.sin(pp), zz), -1)
    weights = np.broadcast_to(w[:, None] * 2 * math.pi / n_lon, zz.shape)
    return (torch.as_tensor(points.reshape(-1, 3).copy(), device=device, dtype=dtype),
            torch.as_tensor(weights.reshape(-1).copy(), device=device, dtype=dtype))
