"""Pointwise intrinsic slab fields from batches of spherical observations."""
import math
import torch
from .sphere import tangent


class SphereBatchField:
    """Finite-mode kernel sum without a dataset-wide coefficient fit.

    Each plate is uniform (None) or a heat-smoothed empirical point batch.
    Truncation can lose positivity and is checked at evaluation points.
    """

    def __init__(self, degree: int, tau: float, L: float, source_tau: float | None = None):
        if degree < 1 or tau <= 0 or L <= 0 or (source_tau is not None and source_tau <= 0):
            raise ValueError("degree >= 1, tau > 0 and L > 0 required")
        self.degree, self.tau, self.L = degree, tau, L
        self.source_tau = tau if source_tau is None else source_tau

    def _weights(self, z: float, device, dtype):
        if not 0 <= z <= self.L:
            raise ValueError("height outside slab")
        l = torch.arange(1, self.degree + 1, device=device, dtype=dtype)
        lam = l * (l + 1)
        k = lam.sqrt()
        den = -torch.expm1(-2 * k * self.L)
        a = torch.exp(-k * z) * (-torch.expm1(-2 * k * (self.L - z))) / den
        b = torch.exp(-k * (self.L - z)) * (-torch.expm1(-2 * k * z)) / den
        ap = -k * torch.exp(-k * z) * (1 + torch.exp(-2 * k * (self.L - z))) / den
        bp = k * torch.exp(-k * (self.L - z)) * (1 + torch.exp(-2 * k * z)) / den
        scale = (2 * l + 1) / (4 * math.pi)
        source_scale = scale * torch.exp(-self.source_tau * lam)
        target_scale = scale * torch.exp(-self.tau * lam)
        return (source_scale * a, target_scale * b,
                source_scale * ap / lam, target_scale * bp / lam)

    def _sum(self, x, points, density_weights, flux_weights):
        if points is None:
            return x.new_zeros(len(x)), x.new_zeros(len(x))
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("plate points must have shape (N,3) with N>0")
        if points.device != x.device or points.dtype != x.dtype:
            raise ValueError("query and plate points must share device and dtype")
        c = (x @ points.T).clamp(-1, 1)
        prev, current = torch.ones_like(c), c
        density = density_weights[0] * current.mean(dim=1)
        potential = flux_weights[0] * current.mean(dim=1)
        for l in range(2, self.degree + 1):
            next_value = ((2 * l - 1) * c * current - (l - 1) * prev) / l
            mean = next_value.mean(dim=1)
            density = density + density_weights[l - 1] * mean
            potential = potential + flux_weights[l - 1] * mean
            prev, current = current, next_value
        return density, potential

    def _scalars(self, x, z, source, target):
        aw, bw, apw, bpw = self._weights(float(z), x.device, x.dtype)
        dr_p, pot_p = self._sum(x, source, aw, apw)
        dr_q, pot_q = self._sum(x, target, bw, bpw)
        return x.new_full((len(x),), 1 / (4 * math.pi)) + dr_p + dr_q, pot_p + pot_q

    def density(self, x: torch.Tensor, z: float, source=None, target=None):
        return self._scalars(x, z, source, target)[0]

    def evaluate(self, x: torch.Tensor, z: float, source=None, target=None):
        """Return vertical density, tangent flux, and intrinsic score."""
        with torch.enable_grad():
            point = x.detach().requires_grad_(True)
            rho, scalar_flux = self._scalars(point, z, source, target)
            if not bool(torch.isfinite(rho).all() and (rho > 0).all()):
                raise ValueError("nonpositive batch density; increase smoothing or degree")
            flux = torch.autograd.grad(scalar_flux.sum() + 0 * point.sum(),
                                       point, retain_graph=True)[0]
            grad_rho = torch.autograd.grad(rho.sum(), point)[0]
            return (rho.detach(), tangent(point, flux).detach(),
                    (tangent(point, grad_rho) / rho[:, None]).detach())

    def velocity(self, x, z, source=None, target=None):
        rho, flux, _ = self.evaluate(x, z, source, target)
        return flux / rho[:, None]
