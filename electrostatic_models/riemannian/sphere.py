"""Small, explicit unit-sphere operations in ambient R^3 coordinates."""
import torch


def normalize(x: torch.Tensor) -> torch.Tensor:
    norm = x.norm(dim=-1, keepdim=True)
    if bool((norm < 1e-12).any()):
        raise ValueError("sphere point has zero norm")
    return x / norm


def tangent(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return u - (x * u).sum(dim=-1, keepdim=True) * x


def expmap(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    u = tangent(x, u)
    r2 = u.square().sum(dim=-1, keepdim=True)
    r = r2.sqrt()
    cosine = torch.where(r2 < 1e-8, 1 - r2 / 2 + r2.square() / 24, r.cos())
    sinc = torch.where(r2 < 1e-8, 1 - r2 / 6 + r2.square() / 120,
                       r.sin() / r.clamp_min(1e-12))
    return normalize(cosine * x + sinc * u)


def logmap(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    dot = (x * y).sum(dim=-1, keepdim=True).clamp(-1, 1)
    orth = tangent(x, y)
    sine = orth.norm(dim=-1, keepdim=True)
    if bool(((dot < -1 + 1e-10) & (sine < 1e-8)).any()):
        raise ValueError("antipodal log map is not unique")
    angle = torch.atan2(sine, dot)
    scale = torch.where(sine < 1e-8, 1 + angle.square() / 6,
                        angle / sine.clamp_min(1e-12))
    return orth * scale


def distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 2 * torch.atan2((x - y).norm(dim=-1), (x + y).norm(dim=-1))


def parallel_transport(x: torch.Tensor, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    denominator = 1 + (x * y).sum(dim=-1, keepdim=True)
    if bool((denominator < 1e-8).any()):
        raise ValueError("parallel transport is ambiguous near antipodes")
    return tangent(y, u - (u * y).sum(dim=-1, keepdim=True) * (x + y) / denominator)


def uniform(n: int, gen: torch.Generator, device: torch.device | str = "cpu",
            dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return normalize(torch.randn(n, 3, generator=gen, device=device, dtype=dtype))


def tangent_normal(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return tangent(x, torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype))


def latitude_longitude(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.asin(x[..., 2].clamp(-1, 1)), torch.atan2(x[..., 1], x[..., 0])
