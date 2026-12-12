"""Interior Fisher-Rao simplex geometry; no electrostatics or boundary process."""
import torch


def _check(p: torch.Tensor) -> None:
    if p.ndim < 1 or p.shape[-1] < 2 or not bool(torch.isfinite(p).all()):
        raise ValueError("invalid simplex coordinates")
    if bool((p <= 0).any()) or not bool(torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-6)):
        raise ValueError("Fisher-Rao operations require interior probabilities summing to one")


def to_sphere(p: torch.Tensor) -> torch.Tensor:
    _check(p)
    return 2 * p.sqrt()


def from_sphere(y: torch.Tensor) -> torch.Tensor:
    if bool((y <= 0).any()) or not bool(torch.allclose(y.norm(dim=-1), y.new_full(y.shape[:-1], 2), atol=1e-6)):
        raise ValueError("point must lie in the positive orthant of radius-2 sphere")
    return (y / 2).square()


def inner(p: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    _check(p)
    if bool((u.sum(-1).abs() > 1e-6).any() or (v.sum(-1).abs() > 1e-6).any()):
        raise ValueError("simplex tangent vectors must sum to zero")
    return (u * v / p).sum(-1)


def distance(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    _check(p); _check(q)
    return 2 * torch.acos((p.sqrt() * q.sqrt()).sum(-1).clamp(-1, 1))


def logmap(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    y, target = to_sphere(p), to_sphere(q)
    dot = (y * target).sum(-1, keepdim=True) / 4
    angle = torch.acos(dot.clamp(-1, 1))
    if bool((angle >= torch.pi / 2).any()):
        raise ValueError("positive-orthant geodesic must stay interior")
    scale = torch.where(angle < 1e-6, 1 + angle.square() / 6,
                        angle / angle.sin().clamp_min(1e-12))
    return p.sqrt() * scale * (target - dot * y)


def expmap(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    _check(p)
    if bool((u.sum(-1).abs() > 1e-6).any()):
        raise ValueError("simplex tangent vectors must sum to zero")
    y, w = to_sphere(p), u / p.sqrt()
    length = w.norm(dim=-1, keepdim=True)
    angle = length / 2
    sinc = torch.where(length < 1e-6, 1 - length.square() / 24,
                       2 * angle.sin() / length.clamp_min(1e-12))
    result = angle.cos() * y + sinc * w
    return from_sphere(result)
