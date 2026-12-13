"""Small, explicit profiles and v3.1 numerical conventions."""
from dataclasses import dataclass

PFGM_Z_MIN, PFGM_Z_MAX = 0.01, 10.0
SIGMA_MIN, SIGMA_MAX = 0.002, 10.0
PLATE_EPS = 0.03
PFGMPP_D = (2, 32)
PLATE_DISTANCES = (3.0, 6.0, 30.0)
SDE_STRENGTHS = (0.0, 0.25, 0.65)
VERSION = "v4-explicit-device"


@dataclass(frozen=True)
class Settings:
    pfgm_steps: int
    pp_steps: int
    efm_steps: int
    batch: int
    charges: int
    ref_charges: int
    width: int
    eval_n: int
    val_n: int
    val_every: int
    ode_steps: int
    ref_n: int
    sde_n: int
    sde_steps: int
    metric_n: int


PROFILES = {
    "smoke": Settings(2, 2, 2, 32, 64, 96, 32, 64, 32, 1, 8, 32, 32, 12, 32),
    "demo": Settings(1500, 2500, 3500, 256, 1024, 2048, 128, 1000, 256, 500, 160, 256, 256, 160, 750),
    "research": Settings(10000, 15000, 30000, 512, 2048, 8192, 256, 5000, 512, 1000, 400, 512, 512, 400, 1000),
}
