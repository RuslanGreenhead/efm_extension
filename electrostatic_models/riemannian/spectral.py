"""Intrinsic Neumann field on S² × [0,L] from real harmonic coefficients."""
import math
import torch
from .harmonics import basis, degrees, coefficients, heat_smooth
from .sphere import tangent, uniform


CONSTANT = 1 / (4 * math.pi)
ZERO_COEFF = 1 / math.sqrt(4 * math.pi)


def uniform_coefficients(lmax: int, *, device="cpu", dtype=torch.float64) -> torch.Tensor:
    result = torch.zeros((lmax + 1) ** 2, device=device, dtype=dtype)
    result[0] = ZERO_COEFF
    return result


def harmonic_bound(coeff: torch.Tensor) -> float:
    """Addition-theorem bound on absolute nonconstant density variation."""
    lmax = math.isqrt(len(coeff)) - 1
    if (lmax + 1) ** 2 != len(coeff):
        raise ValueError("incomplete harmonic coefficient vector")
    total = 0.0
    for l in range(1, lmax + 1):
        block = coeff[l * l:(l + 1) ** 2]
        total += math.sqrt((2 * l + 1) / (4 * math.pi)) * float(block.norm())
    return total


def positivity_margin(coeff: torch.Tensor) -> float:
    return float(coeff[0]) / math.sqrt(4 * math.pi) - harmonic_bound(coeff)


def mix_uniform(coeff: torch.Tensor, fraction: float) -> torch.Tensor:
    if not 0 <= fraction <= 1:
        raise ValueError("uniform mixing fraction must lie in [0,1]")
    result = coeff.clone()
    result[1:] *= 1 - fraction
    result[0] = ZERO_COEFF
    return result


def fitted_coefficients(samples: torch.Tensor, lmax: int, tau: float,
                        uniform_fraction: float = 0.0) -> torch.Tensor:
    return mix_uniform(heat_smooth(coefficients(samples, lmax), tau), uniform_fraction)


class SpectralField:
    """One coefficient set determines r, J, potential, velocity, and score."""

    def __init__(self, p: torch.Tensor, q: torch.Tensor, L: float):
        if L <= 0 or p.shape != q.shape or p.ndim != 1:
            raise ValueError("positive L and matching coefficient vectors required")
        self.lmax = math.isqrt(len(p)) - 1
        if (self.lmax + 1) ** 2 != len(p) or p.device != q.device or p.dtype != q.dtype:
            raise ValueError("complete same-device, same-dtype expansions required")
        if not bool(torch.isfinite(p).all() and torch.isfinite(q).all()):
            raise ValueError("spectral coefficients must be finite")
        if abs(float(p[0]) - ZERO_COEFF) > 1e-6 or abs(float(q[0]) - ZERO_COEFF) > 1e-6:
            raise ValueError("boundary densities must have unit mass")
        self.p, self.q, self.L = p.clone(), q.clone(), float(L)
        self.l = degrees(self.lmax).to(p.device)
        self.eigenvalue = self.l * (self.l + 1)
        self.k = self.eigenvalue[1:].to(p.dtype).sqrt()

    def coefficient_path(self, z: float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height = torch.as_tensor(z, device=self.p.device, dtype=self.p.dtype)
        if bool(((height < 0) | (height > self.L)).any()):
            raise ValueError("height outside capacitor")
        k, L = self.k, self.L
        denominator = -torch.expm1(-2 * k * L)
        a = torch.exp(-k * height) * (-torch.expm1(-2 * k * (L - height))) / denominator
        b = torch.exp(-k * (L - height)) * (-torch.expm1(-2 * k * height)) / denominator
        ap = -k * torch.exp(-k * height) * (1 + torch.exp(-2 * k * (L - height))) / denominator
        bp = k * torch.exp(-k * (L - height)) * (1 + torch.exp(-2 * k * height)) / denominator
        value = torch.cat((self.p[:1], self.p[1:] * a + self.q[1:] * b))
        derivative = torch.cat((self.p[:1] * 0, self.p[1:] * ap + self.q[1:] * bp))
        return value, derivative

    def density(self, x: torch.Tensor, z: float | torch.Tensor) -> torch.Tensor:
        coeff, _ = self.coefficient_path(z)
        return basis(x, self.lmax) @ coeff

    def potential(self, x: torch.Tensor, z: float | torch.Tensor) -> torch.Tensor:
        _, derivative = self.coefficient_path(z)
        coeff = torch.zeros_like(derivative)
        coeff[1:] = -derivative[1:] / self.eigenvalue[1:]
        return -torch.as_tensor(z, device=x.device, dtype=x.dtype) * CONSTANT + basis(x, self.lmax) @ coeff

    def evaluate(self, x: torch.Tensor, z: float | torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return positive density, tangent flux, and intrinsic log-density score."""
        if x.device != self.p.device or x.dtype != self.p.dtype:
            raise ValueError("points and coefficients must share device and dtype")
        with torch.enable_grad():
            point = x.detach().requires_grad_(True)
            y = basis(point, self.lmax)
            coeff, derivative = self.coefficient_path(z)
            rho = y @ coeff
            if bool((rho <= 0).any()) or not bool(torch.isfinite(rho).all()):
                raise ValueError("nonpositive or nonfinite fitted density; adjust fit explicitly")
            flux_weights = torch.zeros_like(derivative)
            flux_weights[1:] = derivative[1:] / self.eigenvalue[1:]
            scalar_flux = y @ flux_weights + 0 * point.sum(dim=-1)
            rho = rho + 0 * point.sum(dim=-1)
            grad_flux = torch.autograd.grad(scalar_flux.sum(), point, retain_graph=True)[0]
            grad_rho = torch.autograd.grad(rho.sum(), point)[0]
            flux = tangent(point, grad_flux)
            score = tangent(point, grad_rho) / rho[:, None]
        return rho.detach(), flux.detach(), score.detach()

    def velocity(self, x: torch.Tensor, z: float | torch.Tensor) -> torch.Tensor:
        rho, flux, _ = self.evaluate(x, z)
        return flux / rho[:, None]

    def sample_density(self, n: int, z: float, gen: torch.Generator,
                       *, require_certificate: bool = True) -> torch.Tensor:
        """Rejection sample the fitted polynomial using a rigorous upper bound."""
        if n < 1:
            raise ValueError("sample count must be positive")
        coeff, _ = self.coefficient_path(z)
        lower = positivity_margin(coeff)
        if require_certificate and lower <= 0:
            raise ValueError("density positivity is not certified")
        upper = CONSTANT + harmonic_bound(coeff)
        accepted = []
        remaining = n
        for _ in range(1000):
            if remaining == 0:
                break
            candidate = uniform(max(64, int(remaining * upper / CONSTANT * 1.4)),
                                gen, self.p.device, self.p.dtype)
            rho = self.density(candidate, z)
            if bool((rho <= 0).any()) or not bool(torch.isfinite(rho).all()):
                raise ValueError("nonpositive fitted density encountered during sampling")
            keep = torch.rand(len(candidate), generator=gen, device=self.p.device,
                              dtype=self.p.dtype) * upper < rho
            chosen = candidate[keep][:remaining]
            accepted.append(chosen)
            remaining -= len(chosen)
        if remaining:
            raise RuntimeError("fitted-density rejection sampler did not finish")
        return torch.cat(accepted)
