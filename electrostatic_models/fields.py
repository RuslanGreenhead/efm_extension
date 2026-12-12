"""Three-dimensional Coulomb fields and the exact interior flux score."""
import math
import torch
from torch import Tensor
from .utils import randn

FOUR_PI = 4 * math.pi


def lift(x: Tensor, z: Tensor | float) -> Tensor:
    height = z.reshape(-1, 1).expand(len(x), 1) if isinstance(z, Tensor) else x.new_full((len(x), 1), z)
    return torch.cat((x, height), dim=1)


def unit(x: Tensor) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-20)


def coulomb(query: Tensor, charges: Tensor, softening: float = 0.0, chunk: int = 128) -> Tensor:
    if len(charges) == 0:
        raise ValueError("empty charge bank")
    out = []
    for u in query.split(chunk):
        d = u[:, None, :] - charges[None, :, :]
        r2 = d.square().sum(-1).add(softening ** 2).clamp_min(1e-24)
        out.append((d * r2.pow(-1.5)[..., None]).mean(1) / FOUR_PI)
    return torch.cat(out)


def efm_field(query: Tensor, p: Tensor, q: Tensor, L: float, softening: float = 0.0) -> Tensor:
    return coulomb(query, lift(p, 0.0), softening) - coulomb(query, lift(q, L), softening)


def cauchy(n: int, gen: torch.Generator, device: torch.device | str) -> Tensor:
    """Two-dimensional Student t with one degree of freedom."""
    return randn(n, 2, gen, device) / randn(n, 1, gen, device).abs().clamp_min(1e-12)


def student_noise(n: int, D: int, gen: torch.Generator, device: torch.device | str) -> Tensor:
    if D < 1:
        raise ValueError("D must be positive")
    return math.sqrt(D) * randn(n, 2, gen, device) / randn(n, D, gen, device).norm(dim=1, keepdim=True).clamp_min(1e-12)


class Capacitor:
    def __init__(self, p: Tensor, q: Tensor, L: float):
        if L <= 0 or len(p) == 0 or len(q) == 0 or p.device != q.device:
            raise ValueError("positive plate distance and nonempty banks on one device required")
        self.p, self.q, self.L = p, q, float(L)

    def field(self, u: Tensor) -> Tensor:
        return efm_field(u, self.p, self.q, self.L)

    def flux_score(self, x: Tensor, z: float, chunk: int = 128) -> tuple[Tensor, Tensor, Tensor]:
        """Return E_x, E_z, and grad_x log(E_z) strictly inside the plates."""
        if not 0 < z < self.L:
            raise ValueError("flux score is defined only in the open slab")
        results = []
        for u in x.split(chunk):
            a, b = z, self.L - z
            dp, dq = u[:, None, :] - self.p, u[:, None, :] - self.q
            rp, rq = dp.square().sum(-1) + a * a, dq.square().sum(-1) + b * b
            wp, wq = rp.pow(-1.5), rq.pow(-1.5)
            ex = ((dp * wp[..., None]).mean(1) - (dq * wq[..., None]).mean(1)) / FOUR_PI
            ez = (a * wp.mean(1) + b * wq.mean(1))[:, None] / FOUR_PI
            grad = -3 / FOUR_PI * (a * (dp * (wp / rp)[..., None]).mean(1) + b * (dq * (wq / rq)[..., None]).mean(1))
            results.append((ex, ez, grad / ez.clamp_min(1e-30)))
        return tuple(torch.cat([r[k] for r in results]) for k in range(3))

    def sample_flux(self, n: int, z: float, gen: torch.Generator) -> Tensor:
        if not 0 < z < self.L:
            raise ValueError("sample inside the open slab")
        device = self.p.device
        choose = torch.rand(n, device=device, generator=gen) < 0.5
        p = self.p[torch.randint(len(self.p), (n,), device=device, generator=gen)]
        q = self.q[torch.randint(len(self.q), (n,), device=device, generator=gen)]
        h = torch.where(choose, z, self.L - z)[:, None]
        return torch.where(choose[:, None], p, q) + h * cauchy(n, gen, device)
