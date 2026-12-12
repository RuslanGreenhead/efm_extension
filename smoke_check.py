"""Two CPU optimizer updates for every method and target; no convergence claim."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from electrostatic_models.config import PROFILES
from electrostatic_models.data import ToyData
from electrostatic_models import pfgm, pfgmpp, efm
from electrostatic_models.fields import Capacitor
from electrostatic_models.metrics import Metrics
from electrostatic_models.solvers import z_grid
from electrostatic_models.training import (SPECS, make_model, regression_loss,
                                           cpu_state, save_atomic, load_checkpoint)
from electrostatic_models.utils import generator, seed_all


def main() -> None:
    torch.set_num_threads(2)
    cfg = PROFILES["smoke"]
    data = ToyData("cpu")
    with TemporaryDirectory() as directory:
        for target in ("swiss_roll", "gaussian_mixture"):
            for spec in SPECS:
                seed_all(42)
                gen = generator(43)
                model = make_model(spec, cfg.width, "cpu")
                optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
                for _ in range(2):
                    if spec.kind == "pfgm":
                        batch = pfgm.training_batch(data, target, cfg.batch, cfg.charges, gen)
                    elif spec.kind == "pp":
                        batch = pfgmpp.training_batch(data, target, cfg.batch, int(spec.param), gen)
                    else:
                        batch = efm.training_batch(data, target, cfg.batch, spec.param, cfg.charges, gen)
                    optimizer.zero_grad(set_to_none=True)
                    loss = regression_loss(model, batch)
                    assert torch.isfinite(loss)
                    loss.backward()
                    optimizer.step()
                model.eval()
                if spec.kind == "pfgm":
                    samples = pfgm.sample(model, 16, generator(9), cfg.ode_steps).samples
                elif spec.kind == "pp":
                    samples = pfgmpp.sample(model, 16, generator(9), cfg.ode_steps)
                else:
                    samples = efm.sample(model, data, 16, generator(9), spec.param, cfg.ode_steps).samples
                reference = data.sample(target, 16, generator(8))
                scores = Metrics(reference, n=16).evaluate(samples)
                assert all(torch.isfinite(torch.tensor(v)) for v in scores.values())
                path = Path(directory) / f"{target}_{spec.kind}_{spec.param}.pt"
                save_atomic({"model": cpu_state(model), "optimizer": optimizer.state_dict()}, path)
                reloaded = make_model(spec, cfg.width, "cpu")
                reloaded.load_state_dict(load_checkpoint(path)["model"])
                assert all(torch.equal(a, b) for a, b in zip(model.parameters(), reloaded.parameters()))
                if spec.kind == "efm" and spec.param == 6:
                    p = data.sample("gaussian", 32, generator(3))
                    q = data.sample(target, 32, generator(4))
                    bank = Capacitor(p, q, 6.0)
                    grid = z_grid(0.15, 5.85, 8)
                    flux = bank.sample_flux(12, 0.15, generator(5))
                    assert torch.isfinite(efm.integrate_sde(bank, flux, grid, 0.25).samples).all()
                    source = data.sample("gaussian", 12, generator(6))
                    assert torch.isfinite(efm.integrate_sde(bank, source, grid, 0.25, model=model).samples).all()
        print("CPU smoke: two optimizer steps, sampling, metrics, checkpoint reload, and both SDE branches passed.")


if __name__ == "__main__":
    main()
