"""Small tangent-plus-positive-vertical networks for spherical field matching."""
import torch
from torch import nn
from .sphere import tangent


class SphereFieldNet(nn.Module):
    def __init__(self, L: float, width: int = 128):
        super().__init__()
        self.L = float(L)
        self.net = nn.Sequential(nn.Linear(4, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 4))
        nn.init.constant_(self.net[-1].bias[3], -2.5)

    def forward(self, x: torch.Tensor, z: torch.Tensor | float
                ) -> tuple[torch.Tensor, torch.Tensor]:
        height = torch.as_tensor(z, device=x.device, dtype=x.dtype)
        height = height.expand(x.shape[:-1])
        raw = self.net(torch.cat((x, (height / self.L)[..., None]), dim=-1))
        return tangent(x, raw[..., :3]), nn.functional.softplus(raw[..., 3]) + 1e-6

    def velocity(self, x: torch.Tensor, z: torch.Tensor | float) -> torch.Tensor:
        flux, rho = self(x, z)
        return flux / rho[..., None]

    def own_score(self, x: torch.Tensor, z: torch.Tensor | float) -> torch.Tensor:
        with torch.enable_grad():
            point = x.detach().requires_grad_(True)
            _, rho = self(point, z)
            ambient = torch.autograd.grad(rho.log().sum(), point)[0]
            return tangent(point, ambient).detach()


def normalized_field(flux: torch.Tensor, density: torch.Tensor
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    norm = (flux.square().sum(-1) + density.square()).sqrt().clamp_min(1e-12)
    return flux / norm[..., None], density / norm
