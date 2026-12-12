"""Shared MLP with the v3.1 method-specific output parameterizations."""
import torch
from torch import nn
from .fields import unit


class MLP(nn.Module):
    def __init__(self, out_dim: int, width: int, depth: int = 3, input_dim: int = 3):
        super().__init__()
        layers = [nn.Linear(input_dim, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(width, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DirectionModel(nn.Module):
    def __init__(self, kind: str, width: int, L: float = 6.0, query_mode: str = "mixed"):
        super().__init__()
        if kind not in {"pfgm", "efm"}:
            raise ValueError(kind)
        self.kind, self.L = kind, float(L)
        self.interior = kind == "efm" and query_mode != "paper"
        self.net = MLP(3, width, input_dim=5 if kind == "efm" else 3)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x, z = u[:, :2], u[:, 2:]
        if self.kind == "pfgm":
            features = torch.cat((torch.asinh(x / (1 + z.abs())), z.clamp_min(1e-6).log()), 1)
            radial = -unit(u)
            weight = 2.0 / (2.0 + u.norm(dim=1, keepdim=True))
            return unit(radial + weight * self.net(features))
        features = torch.cat((torch.asinh(x / 2), 2 * z / self.L - 1,
                              torch.log1p(z.abs()), torch.log1p((self.L - z).abs())), 1)
        raw = self.net(features)
        if self.interior:
            raw = torch.cat((raw[:, :2], nn.functional.softplus(raw[:, 2:])), 1)
        return unit(raw)


class NoiseModel(nn.Module):
    def __init__(self, D: int, width: int):
        super().__init__()
        if D < 1:
            raise ValueError("D must be positive")
        self.D, self.net = D, MLP(2, width)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        a = (1 + sigma.square()).sqrt()
        residual = self.net(torch.cat((x / a, sigma.log()), 1))
        return sigma * x / a.square() - residual / a
