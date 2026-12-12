"""Fixed-reference MMD squared, empirical W1, and radius coverage."""
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .utils import npy


class Metrics:
    def __init__(self, reference: torch.Tensor, n: int):
        if n < 2 or len(reference) < n or not torch.isfinite(reference[:n]).all():
            raise ValueError("at least n finite reference points required")
        self.reference = reference[:n].detach().cpu()
        self.n = n
        self.bandwidth = float(torch.pdist(self.reference).median().clamp_min(1e-3))
        within = torch.cdist(self.reference, self.reference)
        within.fill_diagonal_(float("inf"))
        self.coverage_radius = float(within.min(dim=1).values.median())

    def _pair(self, x: torch.Tensor, y: torch.Tensor):
        if len(x) < self.n or len(y) < self.n:
            raise ValueError("each cloud must contain at least n points")
        return x[:self.n].detach().cpu(), y[:self.n].detach().cpu()

    def mmd(self, x: torch.Tensor, y: torch.Tensor) -> float:
        x, y = self._pair(x, y)
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            return float("nan")
        def kernel(a, b):
            return torch.exp(-torch.cdist(a, b).square() / (2 * self.bandwidth ** 2))
        return float((kernel(x, x).mean() + kernel(y, y).mean()
                      - 2 * kernel(x, y).mean()).clamp_min(0))

    def w1(self, x: torch.Tensor, y: torch.Tensor) -> float:
        x, y = self._pair(x, y)
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            return float("nan")
        cost = cdist(npy(x), npy(y), metric="euclidean")
        i, j = linear_sum_assignment(cost)
        return float(cost[i, j].mean())

    def coverage(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Fraction of target points within the fixed real-data radius of x."""
        x, y = self._pair(x, y)
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            return float("nan")
        return float((torch.cdist(y, x).min(dim=1).values <= self.coverage_radius).float().mean())

    def evaluate(self, x: torch.Tensor, wasserstein: bool = True,
                 coverage: bool = True) -> dict[str, float]:
        if len(x) < self.n:
            raise ValueError("generated cloud is shorter than the fixed metric sample")
        invalid = float((~torch.isfinite(x).all(1)).float().mean())
        result = {"MMD2": float("nan"), "invalid": invalid}
        if wasserstein:
            result["W1"] = float("nan")
        if coverage:
            result["Coverage"] = float("nan")
            result["coverage_radius"] = self.coverage_radius
        if invalid == 0:
            result["MMD2"] = self.mmd(x, self.reference)
            if wasserstein:
                result["W1"] = self.w1(x, self.reference)
            if coverage:
                result["Coverage"] = self.coverage(x, self.reference)
        return result
