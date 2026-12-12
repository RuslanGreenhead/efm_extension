"""EFM field matching and optional direct-flux or learned-drift SDEs."""
import math
import torch
from .config import PLATE_EPS
from .data import ToyData
from .fields import Capacitor, efm_field, lift, unit
from .solvers import PathResult, z_grid, integrate_direction
from .utils import randn, generator, log_uniform


def queries(data: ToyData, target: str, n: int, L: float, mode: str,
            gen: torch.Generator, source: str = "gaussian") -> torch.Tensor:
    device = data.device
    p, q = data.sample(source, n, gen), data.sample(target, n, gen)
    u = torch.rand(n, 1, device=device, generator=gen)
    interpolation = (1 - u) * lift(p, 0.0) + u * lift(q, L)
    if mode == "paper":
        radial = (L / 2 + 0.001 * randn(n, 3, gen, device)).norm(dim=1, keepdim=True)
        return interpolation + radial * unit(randn(n, 3, gen, device))
    box = lift(10 * torch.rand(n, 2, device=device, generator=gen) - 5,
               PLATE_EPS + (L - 2 * PLATE_EPS) * u)
    if mode == "box":
        return box
    if mode != "mixed":
        raise ValueError(mode)
    h = log_uniform(n, PLATE_EPS, L / 2, gen, device)
    src = torch.rand(n, 1, device=device, generator=gen) < 0.5
    near = lift(torch.where(src, p, q) + randn(n, 2, gen, device) * (0.12 + h * 0.65),
                torch.where(src, h, L - h))
    middle = lift(interpolation[:, :2] + 0.6 * randn(n, 2, gen, device),
                  PLATE_EPS + (L - 2 * PLATE_EPS) * u)
    mix = torch.rand(n, 1, device=device, generator=gen)
    return torch.where(mix < 0.25, box, torch.where(mix < 0.5, middle, near))


@torch.no_grad()
def training_batch(data: ToyData, target: str, n: int, L: float, bank_n: int,
                   gen: torch.Generator, bank: tuple[torch.Tensor, torch.Tensor] | None = None,
                   mode: str = "mixed", validation: bool = False,
                   source: str = "gaussian"):
    p, q = bank if bank is not None else (
        data.sample(source, bank_n, gen), data.sample(target, bank_n, gen))
    query = queries(data, target, n, L, "mixed" if validation else mode, gen, source)
    exact = efm_field(query, p, q, L, 0.0 if validation else 0.005)
    return (query,), unit(exact)


@torch.no_grad()
def sample(model, data: ToyData, n: int, gen: torch.Generator, L: float,
           steps: int, initial: torch.Tensor | None = None,
           method: str = "heun", source: str = "gaussian") -> PathResult:
    x = data.sample(source, n, gen) if initial is None else initial.to(data.device)
    grid = z_grid(PLATE_EPS, L - PLATE_EPS, steps, device=data.device)
    return integrate_direction(model, x, grid, 1, method)


@torch.no_grad()
def integrate_sde(bank: Capacitor, x0: torch.Tensor, grid: torch.Tensor,
                  g0: float = 0.0, model=None, seed: int = 0,
                  score_correction: bool = True) -> PathResult:
    """Euler or Euler-Maruyama. model=None uses the bank for both v and score."""
    if g0 < 0 or len(grid) < 2 or not bool(torch.all(grid[1:] > grid[:-1])):
        raise ValueError("positive increasing grid and nonnegative noise required")
    if not (0 < float(grid[0]) < float(grid[-1]) < bank.L):
        raise ValueError("SDE grid must stay inside the open slab")
    device = x0.device
    gen = generator(seed, device)
    x, paths = x0.clone(), [lift(x0, grid[0])]
    counts = {"wrong_sign": 0, "floor": 0, "clip": 0, "states": 0}
    field_calls = score_calls = network_calls = 0
    for za, zb in zip(grid[:-1], grid[1:]):
        z, h = float(za), zb - za
        score = None
        if model is None or (g0 != 0 and score_correction):
            ex, ez, score = bank.flux_score(x, z)
            field_calls += 1
            score_calls += int(g0 != 0 and score_correction)
        if model is None:
            v = ex / ez
        else:
            pred = model(lift(x, za))
            network_calls += 1
            vz = pred[:, 2:]
            counts["states"] += len(x)
            counts["wrong_sign"] += int((vz <= 0).sum())
            counts["floor"] += int((vz < 1e-4).sum())
            v = pred[:, :2] / vz.clamp_min(1e-4)
            counts["clip"] += int((v.abs() > 1e4).any(1).sum())
            v = v.clamp(-1e4, 1e4)
        g = g0 * math.sin(math.pi * (z - float(grid[0])) / float(grid[-1] - grid[0]))
        drift = v + 0.5 * g * g * score if g0 != 0 and score_correction else v
        x = x + h * drift
        if g0 != 0:
            x = x + g * h.sqrt() * randn(len(x), 2, gen, device)
        paths.append(lift(x, zb))
    denom = max(1, counts["states"])
    info = {k: counts[k] / denom for k in ("wrong_sign", "floor", "clip")}
    info.update(invalid=float((~torch.isfinite(x).all(1)).float().mean()),
                nfe=len(grid) - 1, direct_field_calls=field_calls,
                score_calls=score_calls, network_calls=network_calls)
    return PathResult(torch.stack(paths, 1), info)
