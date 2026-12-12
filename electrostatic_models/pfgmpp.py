"""PFGM++ Student perturbation, scaled-noise regression, and sigma ODE."""
import torch
from .config import SIGMA_MIN, SIGMA_MAX
from .data import ToyData
from .fields import student_noise
from .solvers import z_grid
from .utils import randn, log_uniform


def sigma_queries(n: int, gen: torch.Generator, device: torch.device | str) -> torch.Tensor:
    a = log_uniform(n, SIGMA_MIN, SIGMA_MAX, gen, device)
    b = (randn(n, 1, gen, device) - 1).exp().clamp(SIGMA_MIN, SIGMA_MAX)
    return torch.where(torch.rand(n, 1, device=device, generator=gen) < 0.7, a, b)


@torch.no_grad()
def training_batch(data: ToyData, target: str, n: int, D: int, gen: torch.Generator):
    y = data.sample(target, n, gen)
    sigma = sigma_queries(n, gen, data.device)
    eps = student_noise(n, D, gen, data.device)
    return (y + sigma * eps, sigma), eps


@torch.no_grad()
def sample(model, n: int, gen: torch.Generator, steps: int,
           initial: torch.Tensor | None = None, method: str = "heun") -> torch.Tensor:
    if method not in {"heun", "euler"}:
        raise ValueError(method)
    device = next(model.parameters()).device
    x = SIGMA_MAX * student_noise(n, model.D, gen, device) if initial is None else initial.to(device).clone()
    grid = z_grid(SIGMA_MAX, SIGMA_MIN, steps, "geometric", device)
    for za, zb in zip(grid[:-1], grid[1:]):
        h = zb - za
        v = model(x, za.expand(n, 1))
        if method == "heun":
            v = (v + model(x + h * v, zb.expand(n, 1))) / 2
        x = x + h * v
    return x
