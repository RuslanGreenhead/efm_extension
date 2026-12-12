"""Fixed-seed algebraic comparisons to the local, untracked v3.1 notebook."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from electrostatic_models.config import PROFILES, PFGM_Z_MIN, PFGM_Z_MAX, SIGMA_MIN, SIGMA_MAX, PLATE_EPS
from electrostatic_models.data import ToyData
from electrostatic_models import efm, pfgm, pfgmpp
from electrostatic_models.fields import lift, unit, coulomb, efm_field, cauchy, student_noise
from electrostatic_models.models import DirectionModel, NoiseModel
from electrostatic_models.training import ModelSpec
from electrostatic_models.solvers import z_grid, integrate_direction
from electrostatic_models.utils import generator

NOTEBOOK = Path(__file__).resolve().parents[1] / "1_EFM_toy.ipynb"


def original_functions():
    if not NOTEBOOK.exists():
        pytest.skip("local v3.1 notebook is intentionally excluded from Git")
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    names = {"log_uniform", "pfgm_queries", "sigma_queries", "efm_queries",
             "training_batch", "PathResult",
             "MLP", "DirectionModel", "NoiseModel", "z_grid", "integrate_direction",
             "sample_pp", "cauchy", "student_noise"}
    data = ToyData()
    namespace = dict(torch=torch, nn=nn, math=math, Tensor=torch.Tensor,
                     dataclass=__import__("dataclasses").dataclass, DATA=data,
                     DEVICE=torch.device("cpu"), CFG=PROFILES["smoke"],
                     EFM_QUERY_MODE="mixed", ODE_METHOD="heun", PFGM_Z_MIN=PFGM_Z_MIN,
                     PFGM_Z_MAX=PFGM_Z_MAX, SIGMA_MIN=SIGMA_MIN,
                     SIGMA_MAX=SIGMA_MAX, PLATE_EPS=PLATE_EPS,
                     lift=lift, unit=unit, coulomb=coulomb, efm_field=efm_field,
                     randn=lambda n, d, gen=None: torch.randn(n, d, generator=gen))
    for i in (7, 9, 13):
        tree = ast.parse("".join(cells[i]["source"]))
        selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                    and node.name in names]
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace, data


def test_queries_and_perturbations_match_v31():
    old, data = original_functions()
    for D in (8, 32):
        assert torch.equal(old["student_noise"](16, D, generator(9)),
                           student_noise(16, D, generator(9), "cpu"))
    assert torch.equal(old["cauchy"](16, generator(9)),
                       cauchy(16, generator(9), "cpu"))
    for target in ("swiss_roll", "gaussian_mixture"):
        assert torch.equal(old["pfgm_queries"](target, 16, generator(11)),
                           pfgm.queries(data, target, 16, generator(11)))
        for mode in ("mixed", "box", "paper"):
            assert torch.equal(old["efm_queries"](target, 16, 6.0, mode, generator(12)),
                               efm.queries(data, target, 16, 6.0, mode, generator(12)))
    assert torch.equal(old["sigma_queries"](16, generator(13)),
                       pfgmpp.sigma_queries(16, generator(13), "cpu"))
    bank = (data.sample("gaussian", 32, generator(17)),
            data.sample("swiss_roll", 32, generator(18)))
    for spec in (ModelSpec("pfgm"), ModelSpec("pp", 8), ModelSpec("efm", 6)):
        before = old["training_batch"](spec, "swiss_roll", 16, generator(19),
                                       bank_n=32, bank=bank)
        if spec.kind == "pfgm":
            after = pfgm.training_batch(data, "swiss_roll", 16, 32,
                                        generator(19), q=bank[1])
        elif spec.kind == "pp":
            after = pfgmpp.training_batch(data, "swiss_roll", 16, 8,
                                          generator(19))
        else:
            after = efm.training_batch(data, "swiss_roll", 16, 6, 32,
                                       generator(19), bank=bank)
        assert all(torch.equal(a, b) for a, b in zip(before[0], after[0]))
        assert torch.equal(before[1], after[1])


def test_models_grids_and_samplers_match_v31():
    old, data = original_functions()
    for kind in ("pfgm", "efm"):
        torch.manual_seed(2)
        before = old["DirectionModel"](kind, 6.0)
        after = DirectionModel(kind, 32, 6.0)
        after.load_state_dict(before.state_dict())
        u = lift(torch.randn(8, 2), 0.5)
        assert torch.equal(before(u), after(u))
        grid = z_grid(0.03, 5.97, 8)
        assert torch.equal(old["z_grid"](0.03, 5.97, 8), grid)
        x0 = torch.randn(8, 2)
        assert torch.equal(old["integrate_direction"](before, x0, grid, 1 if kind == "efm" else -1).paths,
                           integrate_direction(after, x0, grid, 1 if kind == "efm" else -1).paths)
    before = old["NoiseModel"](8)
    after = NoiseModel(8, 32)
    after.load_state_dict(before.state_dict())
    x = torch.randn(8, 2)
    sigma = torch.full((8, 1), 0.5)
    assert torch.equal(before(x, sigma), after(x, sigma))
    assert torch.equal(old["sample_pp"](before, 8, generator(5), steps=8),
                       pfgmpp.sample(after, 8, generator(5), steps=8))
