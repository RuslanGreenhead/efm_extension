"""Verified latitude/longitude CSV loading and reproducible Earth splits."""
import csv
import hashlib
import math
from pathlib import Path
from urllib.request import urlopen
import torch

EARTH_REVISION = "51cd13eb04e112764cff788e456394548f377104"
EARTH_SOURCE = "https://github.com/louaaron/Scaling-Riemannian-Diffusion"
EARTH_FILES = {
    "earthquake": ("quakes.csv", 6120, "dea199ef57e01ea38376338093329682640507dcd52cc40b41c68ace2ba0b5a6"),
    "fire": ("fire.csv", 12809, "eca3b30b52d26f60c892c81283bea4d29ba1d85bca8a23c195f210ef634e28f1"),
}


def fetch_earth(name: str, directory: Path) -> tuple[Path, dict]:
    """Download a pinned upstream CSV once; never silently accept changed bytes."""
    filename, count, expected = EARTH_FILES[name]
    url = (f"https://raw.githubusercontent.com/louaaron/Scaling-Riemannian-Diffusion/"
           f"{EARTH_REVISION}/earth_science/data_raw/{filename}")
    path = directory / filename
    if not path.exists():
        raw = urlopen(url, timeout=30).read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("downloaded Earth file hash differs from pinned source")
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("stored Earth file hash differs from pinned source")
    return path, dict(source=EARTH_SOURCE, revision=EARTH_REVISION, url=url,
                      expected_count=count, sha256=expected)


def read_earth(path: Path, *, device="cpu", dtype=torch.float64
               ) -> tuple[torch.Tensor, dict]:
    raw = path.read_bytes()
    rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
    if rows and [part.upper() for part in rows[0]] == ["LATITUDE", "LONGITUDE"]:
        rows = rows[1:]
    if not rows or any(len(row) != 2 for row in rows):
        raise ValueError("expected two latitude/longitude columns")
    latitude = torch.tensor([float(row[0]) for row in rows], device=device, dtype=dtype)
    longitude = torch.tensor([float(row[1]) for row in rows], device=device, dtype=dtype)
    if not bool(torch.isfinite(latitude).all() and torch.isfinite(longitude).all()):
        raise ValueError("nonfinite Earth coordinates")
    if bool((latitude.abs() > 90).any() or (longitude.abs() > 180).any()):
        raise ValueError("Earth coordinates outside degree bounds")
    lat, lon = latitude * (math.pi / 180), longitude * (math.pi / 180)
    points = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=1)
    return points, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                        count=len(rows), convention="latitude,longitude degrees; x=cos(lat)cos(lon), y=cos(lat)sin(lon), z=sin(lat)")


def split_earth(points: torch.Tensor, seed: int = 0) -> dict[str, torch.Tensor]:
    n = len(points) // 10
    if n < 2:
        raise ValueError("at least 20 Earth points required")
    order = torch.randperm(len(points), generator=torch.Generator().manual_seed(seed)).to(points.device)
    return {"train": points[order[:-2 * n]],
            "val": points[order[-2 * n:-n]],
            "test": points[order[-n:]]}
