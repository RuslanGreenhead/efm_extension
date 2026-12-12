"""Fixed grids and field-line ODE integration."""
import math
from dataclasses import dataclass
import torch
from torch import Tensor
from .fields import lift


@dataclass
class PathResult:
    paths: Tensor
    diagnostics: dict

    @property
    def samples(self) -> Tensor:
        return self.paths[:, -1, :2]


def z_grid(z0: float, z1: float, n: int, kind: str = "cosine",
           device: torch.device | str = "cpu") -> Tensor:
    if n < 1 or z0 == z1:
        raise ValueError("nonzero interval and at least one step required")
    if kind not in {"cosine", "geometric", "linear"}:
        raise ValueError(kind)
    t = torch.linspace(0, 1, n + 1, device=device)
    if kind == "geometric":
        if z0 <= 0 or z1 <= 0:
            raise ValueError("geometric endpoints must be positive")
        return torch.exp(math.log(z0) + (math.log(z1) - math.log(z0)) * t)
    if kind == "linear":
        return z0 + (z1 - z0) * t
    return z0 + (z1 - z0) * (1 - torch.cos(math.pi * t)) / 2


@torch.no_grad()
def integrate_direction(field, x0: Tensor, grid: Tensor, sign: int, method: str = "heun",
                        stabilize: bool = True, direct: bool = False,
                        floor: float = 1e-4, max_slope: float = 1e4) -> PathResult:
    if method not in {"heun", "euler"} or sign not in {-1, 1}:
        raise ValueError("invalid solver method or field sign")
    x = x0.clone()
    paths = [lift(x, grid[0])]
    counts = {"wrong_sign": 0, "floor": 0, "clip": 0, "states": 0}
    nfe = 0

    def velocity(state: Tensor, z: Tensor) -> Tensor:
        nonlocal nfe
        nfe += 1
        out = field(lift(state, z))
        vz = out[:, 2:]
        if direct:
            return out[:, :2] / vz
        bad = sign * vz <= 0
        small = sign * vz < floor
        counts["wrong_sign"] += int(bad.sum())
        counts["floor"] += int(small.sum())
        counts["states"] += len(state)
        denom = sign * (sign * vz).clamp_min(floor) if stabilize else torch.where(bad, torch.nan, vz)
        v = out[:, :2] / denom
        counts["clip"] += int((v.abs() > max_slope).any(1).sum())
        return v.clamp(-max_slope, max_slope) if stabilize else v

    for za, zb in zip(grid[:-1], grid[1:]):
        h = zb - za
        v = velocity(x, za)
        if method == "heun":
            v = (v + velocity(x + h * v, zb)) / 2
        x = x + h * v
        paths.append(lift(x, zb))
    denom = max(1, counts["states"])
    info = {k: counts[k] / denom for k in ("wrong_sign", "floor", "clip")}
    info.update(nfe=nfe, invalid=float((~torch.isfinite(x).all(1)).float().mean()))
    return PathResult(torch.stack(paths, 1), info)
