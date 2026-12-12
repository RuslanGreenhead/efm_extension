"""Fixed-reference metrics for equal-size samples on the unit sphere."""
import math
import torch
from scipy.optimize import linear_sum_assignment
from .sphere import distance


class SphereMetrics:
    def __init__(self, reference: torch.Tensor, n: int):
        if n < 2 or len(reference) < n or not bool(torch.isfinite(reference[:n]).all()):
            raise ValueError("at least n finite reference points required")
        self.reference = reference[:n].detach().cpu().double()
        if bool(((self.reference.norm(dim=1) - 1).abs() > 1e-4).any()):
            raise ValueError("reference points must lie on the unit sphere")
        self.n = n
        chord = torch.pdist(self.reference)
        self.bandwidth = float(chord.median().clamp_min(1e-6))
        within = distance(self.reference[:, None], self.reference[None])
        within.fill_diagonal_(float("inf"))
        self.coverage_radius = float(within.min(dim=1).values.median())

    def evaluate(self, generated: torch.Tensor) -> dict[str, float]:
        if len(generated) < self.n:
            raise ValueError("generated cloud shorter than fixed sample count")
        x = generated[:self.n].detach().cpu().double()
        y = self.reference
        finite = torch.isfinite(x).all(1)
        norm_error = (x.norm(dim=1) - 1).abs()
        invalid = float((~finite | (norm_error > 1e-4)).double().mean())
        result = dict(MMD2=math.nan, W1=math.nan, Coverage=math.nan,
                      invalid=invalid, coverage_radius=self.coverage_radius,
                      bandwidth=self.bandwidth, n=self.n,
                      mean_norm_error=float(norm_error.mean()) if bool(finite.all()) else math.nan)
        if invalid:
            return result
        h2 = 2 * self.bandwidth ** 2
        kernel = lambda a, b: torch.exp(-torch.cdist(a, b).square() / h2)
        result["MMD2"] = float((kernel(x, x).mean() + kernel(y, y).mean()
                                 - 2 * kernel(x, y).mean()).clamp_min(0))
        cost = distance(x[:, None], y[None]).numpy()
        i, j = linear_sum_assignment(cost)
        result["W1"] = float(cost[i, j].mean())
        result["Coverage"] = float((torch.as_tensor(cost).min(dim=0).values
                                     <= self.coverage_radius).double().mean())
        return result
