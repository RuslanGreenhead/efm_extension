"""Optional charge banks and inexpensive field-direction diagnostics."""
import torch
from .data import ToyData
from .fields import lift, unit
from .utils import generator


@torch.no_grad()
def make_reference(data: ToyData, target: str, seed: int, n: int,
                   source: str = "gaussian"):
    gen = generator(seed + 3100, data.device)
    return data.sample(source, n, gen), data.sample(target, n, gen)


@torch.no_grad()
def field_diagnostics(model, bank):
    g = torch.linspace(-4, 4, 31, device=bank.p.device)
    xx, yy = torch.meshgrid(g, g, indexing="xy")
    xy = torch.stack((xx.flatten(), yy.flatten()), 1)
    rows = []
    for frac in (0.02, 0.5, 0.98):
        u = lift(xy, bank.L * frac)
        e, f = bank.field(u), model(u)
        cosine = (unit(e) * unit(f)).sum(1).clamp(-1, 1)
        rows.append(dict(z_fraction=frac, cosine=float(cosine.mean()),
                         wrong_sign=float((f[:, 2] <= 0).float().mean()),
                         small_z=float((f[:, 2] < 1e-4).float().mean())))
    return rows
