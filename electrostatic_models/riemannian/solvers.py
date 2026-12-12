"""Exponential-map Euler/Heun and first-order geodesic random walk."""
from dataclasses import dataclass
import torch
from .sphere import expmap, parallel_transport, tangent_normal


@dataclass
class SpherePath:
    paths: torch.Tensor
    nfe: int

    @property
    def samples(self) -> torch.Tensor:
        return self.paths[:, -1]


def _check_grid(grid: torch.Tensor) -> None:
    if grid.ndim != 1 or len(grid) < 2 or not bool(torch.all(grid[1:] > grid[:-1])):
        raise ValueError("integration grid must be strictly increasing")


def integrate_ode(velocity, x0: torch.Tensor, grid: torch.Tensor,
                  method: str = "heun") -> SpherePath:
    _check_grid(grid)
    if method not in {"euler", "heun"}:
        raise ValueError(method)
    x, history, nfe = x0.detach().clone(), [x0.detach().clone()], 0
    for left, right in zip(grid[:-1], grid[1:]):
        h = right - left
        first = velocity(x, left)
        nfe += 1
        if method == "heun":
            predicted = expmap(x, h * first)
            second = velocity(predicted, right)
            nfe += 1
            second = parallel_transport(predicted, x, second)
            step = h * (first + second) / 2
        else:
            step = h * first
        x = expmap(x, step).detach()
        history.append(x)
    return SpherePath(torch.stack(history, dim=1), nfe)


def integrate_sde(velocity, score, x0: torch.Tensor, grid: torch.Tensor,
                  sigma: float, gen: torch.Generator,
                  corrected: bool = True) -> SpherePath:
    """Scalar x-independent noise; score correction preserves exact marginals in continuous time."""
    _check_grid(grid)
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    x, history = x0.detach().clone(), [x0.detach().clone()]
    for left, right in zip(grid[:-1], grid[1:]):
        h = right - left
        drift = velocity(x, left)
        if sigma and corrected:
            drift = drift + 0.5 * sigma * sigma * score(x, left)
        noise = (sigma * h.sqrt() * tangent_normal(x, gen)
                 if sigma else torch.zeros_like(x))
        x = expmap(x, h * drift + noise).detach()
        history.append(x)
    evaluations_per_step = 2 if sigma and corrected else 1
    return SpherePath(torch.stack(history, dim=1), (len(grid) - 1) * evaluations_per_step)
