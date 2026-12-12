"""PFGM reverse field target, queries, far-field prior, and sampler."""
import torch
from .config import PFGM_Z_MIN, PFGM_Z_MAX
from .data import ToyData
from .fields import lift, unit, coulomb, cauchy
from .solvers import z_grid, integrate_direction, PathResult
from .utils import randn, log_uniform


def queries(data: ToyData, target: str, n: int, gen: torch.Generator) -> torch.Tensor:
    device = data.device
    y = data.sample(target, n, gen)
    z = log_uniform(n, PFGM_Z_MIN, PFGM_Z_MAX, gen, device)
    local = torch.rand(n, 1, device=device, generator=gen) < 0.25
    return lift(y + z * torch.where(local, randn(n, 2, gen, device), cauchy(n, gen, device)), z)


@torch.no_grad()
def training_batch(data: ToyData, target: str, n: int, bank_n: int,
                   gen: torch.Generator, q: torch.Tensor | None = None,
                   validation: bool = False):
    # v3.1 also sampled an unused P bank here. Its removal changes RNG streams,
    # so new checkpoints carry a new version.
    q = data.sample(target, bank_n, gen) if q is None else q
    query = queries(data, target, n, gen)
    reverse = -coulomb(query, lift(q, 0.0), 0.0 if validation else 0.005)
    return (query,), unit(reverse)


@torch.no_grad()
def sample(model, n: int, gen: torch.Generator, steps: int,
           initial: torch.Tensor | None = None, method: str = "heun") -> PathResult:
    device = next(model.parameters()).device
    x = PFGM_Z_MAX * cauchy(n, gen, device) if initial is None else initial.to(device)
    grid = z_grid(PFGM_Z_MAX, PFGM_Z_MIN, steps, "geometric", device)
    return integrate_direction(model, x, grid, -1, method)
