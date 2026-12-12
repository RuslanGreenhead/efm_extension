"""Model specs, regression loss, and versioned local checkpoint helpers.

The optimizer and training loop live in the experiment notebook.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from .config import VERSION, PFGMPP_D, PLATE_DISTANCES
from .models import DirectionModel, NoiseModel


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    param: float = 0.0

    @property
    def name(self) -> str:
        return {"pfgm": "PFGM", "pp": f"PFGM++ D={int(self.param)}",
                "efm": f"EFM L={self.param:g}"}[self.kind]


SPECS = (ModelSpec("pfgm"), *(ModelSpec("pp", d) for d in PFGMPP_D),
         *(ModelSpec("efm", L) for L in PLATE_DISTANCES))


def make_model(spec: ModelSpec, width: int, device: torch.device | str,
               query_mode: str = "mixed") -> torch.nn.Module:
    model = NoiseModel(int(spec.param), width) if spec.kind == "pp" else (
        DirectionModel(spec.kind, width, spec.param, query_mode))
    return model.to(device)


def regression_loss(model, batch) -> torch.Tensor:
    args, target = batch
    return (model(*args) - target).square().mean()


def checkpoint_path(directory: Path, target: str, seed: int, spec: ModelSpec,
                    settings, query_mode: str = "mixed", solver: str = "heun") -> Path:
    config = dict(version=VERSION, profile=asdict(settings), target=target, seed=seed,
                  spec=asdict(spec), mode=query_mode, solver=solver)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return directory / f"{target}_{seed}_{spec.kind}_{spec.param:g}_{digest}.pt"


def cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    # Checkpoints contain Python objects; load only files created by this project.
    return torch.load(path, map_location="cpu", weights_only=False)
