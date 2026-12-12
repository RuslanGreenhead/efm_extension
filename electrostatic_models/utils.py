"""Explicit RNG and tensor conversion helpers."""
import math
import random
import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def randn(n: int, d: int, gen: torch.Generator, device: torch.device | str) -> torch.Tensor:
    return torch.randn(n, d, device=device, generator=gen)


def log_uniform(n: int, lo: float, hi: float, gen: torch.Generator,
                device: torch.device | str) -> torch.Tensor:
    u = torch.rand(n, 1, device=device, generator=gen)
    return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * u)


def npy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()
