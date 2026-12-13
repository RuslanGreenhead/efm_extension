"""Plain Matplotlib views of spherical samples, Earth maps, and paths."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
import torch
from .sphere import latitude_longitude


def _numpy(x):
    return x.detach().cpu().numpy()


def _frame(ax):
    longitude = np.linspace(0, 2 * np.pi, 18)
    polar = np.linspace(0, np.pi, 10)
    xx = np.outer(np.cos(longitude), np.sin(polar))
    yy = np.outer(np.sin(longitude), np.sin(polar))
    zz = np.outer(np.ones_like(longitude), np.cos(polar))
    ax.plot_surface(xx, yy, zz, color="0.82", alpha=.18,
                    linewidth=0, shade=False)
    ax.plot_wireframe(xx, yy, zz, color="0.65", linewidth=.35, alpha=.35)
    ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel="$x_3$",
           xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
    ax.set_box_aspect((1, 1, 1))


def sphere_clouds(clouds: dict, save_path=None):
    fig = plt.figure(figsize=(3.5 * len(clouds), 3.5), layout="constrained")
    for i, (name, cloud) in enumerate(clouds.items(), 1):
        ax = fig.add_subplot(1, len(clouds), i, projection="3d")
        points = _numpy(cloud)
        _frame(ax)
        ax.scatter(*points.T, s=5, alpha=.65)
        ax.set_title(name)
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def sphere_paths(paths, source, target, title: str, n: int = 35, save_path=None):
    fig = plt.figure(figsize=(7, 5.5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    p, q, lines = _numpy(source), _numpy(target), _numpy(paths[:n])
    _frame(ax)
    ax.scatter(*p.T, s=3, alpha=.18, color="C0", label="Source")
    ax.scatter(*q.T, s=3, alpha=.18, color="C1", label="Target")
    for line in lines:
        ax.plot(*line.T, color="0.35", lw=.9, alpha=.65)
    ax.scatter(*lines[:, 0].T, s=14, color="C0", label="Starts")
    ax.scatter(*lines[:, -1].T, s=18, color="k", label="Destinations")
    ax.set_title(title)
    ax.legend(fontsize=8)
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def mollweide_clouds(clouds: dict, save_path=None):
    fig, axes = plt.subplots(1, len(clouds), figsize=(4 * len(clouds), 2.8),
                             subplot_kw={"projection": "mollweide"}, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (name, cloud) in zip(axes, clouds.items()):
        lat, lon = latitude_longitude(cloud)
        ax.scatter(_numpy(lon), _numpy(lat), s=3, alpha=.6)
        ax.grid(alpha=.3)
        ax.set_title(name)
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def _earth_grid():
    lon_edges = np.linspace(-np.pi, np.pi, 182)
    lat_edges = np.linspace(-np.pi / 2, np.pi / 2, 92)
    lon, lat = np.meshgrid((lon_edges[:-1] + lon_edges[1:]) / 2,
                           (lat_edges[:-1] + lat_edges[1:]) / 2)
    xyz = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                    np.sin(lat)), axis=-1).reshape(-1, 3)
    return lon_edges, lat_edges, xyz


def _coastlines():
    path = Path(__file__).with_name("assets") / "ne_110m_land.geojson"
    features = json.loads(path.read_text())["features"]
    segments = []
    for feature in features:
        geometry = feature.get("geometry")
        if not geometry:
            continue
        polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                    else [geometry["coordinates"]])
        for polygon in polygons:
            line = np.asarray(polygon[0], dtype=float)
            cuts = np.flatnonzero(np.abs(np.diff(line[:, 0])) > 180) + 1
            segments.extend(np.deg2rad(part) for part in np.split(line, cuts)
                            if len(part) > 1)
    return segments


def _map_frame(ax, coast):
    ax.add_collection(LineCollection(coast, colors="0.35", linewidths=.35,
                                   alpha=.7, transform=ax.transData))
    ax.grid(alpha=.2, linewidth=.4)
    ax.set_xticks(np.deg2rad((-120, -60, 0, 60, 120)))
    ax.set_yticks(np.deg2rad((-60, -30, 0, 30, 60)))


def _spherical_kde(samples, xyz, kappa=45.0):
    points = _numpy(samples).astype(float)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    density = np.zeros(len(xyz))
    for start in range(0, len(points), 256):
        cosine = np.clip(xyz @ points[start:start + 256].T, -1, 1)
        density += np.exp(kappa * (cosine - 1)).sum(axis=1)
    density *= kappa / (2 * np.pi * (1 - np.exp(-2 * kappa)) * len(points))
    return density


def _density_panel(ax, density, edges, norm, coast, title):
    lon_edges, lat_edges = edges
    ax.pcolormesh(lon_edges, lat_edges, np.clip(density, norm.vmin, norm.vmax),
                  cmap="YlGnBu", norm=norm, shading="flat", rasterized=True)
    _map_frame(ax, coast)
    ax.set_title(title)


def earth_fit_maps(observed, fitted_samples, field, save_path=None):
    """Show observed points and KDE beside samples and exact harmonic density."""
    lon_edges, lat_edges, xyz = _earth_grid()
    shape = (len(lat_edges) - 1, len(lon_edges) - 1)
    raw_density = _spherical_kde(observed, xyz).reshape(shape)
    grid = torch.as_tensor(xyz, device=field.p.device, dtype=field.p.dtype)
    with torch.no_grad():
        fitted_density = np.concatenate([
            _numpy(field.density(part, field.L))
            for part in grid.split(2048)]).reshape(shape)
    if np.any(fitted_density <= 0):
        raise ValueError("fitted Earth density is nonpositive on the plotting grid")
    vmax = max(float(raw_density.max()), float(fitted_density.max()))
    norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    coast = _coastlines()
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5),
                             subplot_kw={"projection": "mollweide"}, layout="constrained")
    for ax, cloud, title in ((axes[0, 0], observed, "Observed training subset"),
                             (axes[0, 1], fitted_samples, "Fitted target samples")):
        lat, lon = latitude_longitude(cloud)
        ax.scatter(_numpy(lon), _numpy(lat), s=2, alpha=.55, color="C0")
        _map_frame(ax, coast)
        ax.set_title(title)
    _density_panel(axes[1, 0], raw_density, (lon_edges, lat_edges), norm,
                   coast, "Observed density (KDE)")
    _density_panel(axes[1, 1], fitted_density, (lon_edges, lat_edges), norm,
                   coast, "Fitted harmonic density")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="YlGnBu"), ax=axes[1],
                 orientation="horizontal", shrink=.55, label="Density / steradian")
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def earth_density_clouds(clouds: dict, save_path=None):
    """Compare endpoint sample KDEs on Earth maps with one color scale."""
    lon_edges, lat_edges, xyz = _earth_grid()
    shape = (len(lat_edges) - 1, len(lon_edges) - 1)
    densities = {name: _spherical_kde(cloud, xyz).reshape(shape)
                 for name, cloud in clouds.items()}
    vmax = max(float(d.max()) for d in densities.values())
    norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    coast = _coastlines()
    ncols = min(3, len(clouds))
    nrows = math.ceil(len(clouds) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.3 * nrows),
                             subplot_kw={"projection": "mollweide"},
                             layout="constrained", squeeze=False)
    for ax, (name, density) in zip(axes.flat, densities.items()):
        _density_panel(ax, density, (lon_edges, lat_edges), norm, coast, name)
    for ax in list(axes.flat)[len(clouds):]:
        ax.set_visible(False)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="YlGnBu"), ax=axes,
                 orientation="horizontal", shrink=.5, label="Density / steradian")
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def earth_sample_density_maps(clouds: dict, save_path=None):
    """Earth sample dots above area-density KDEs, with shared density scale."""
    lon_edges, lat_edges, xyz = _earth_grid()
    shape = (len(lat_edges) - 1, len(lon_edges) - 1)
    densities = [_spherical_kde(cloud, xyz).reshape(shape) for cloud in clouds.values()]
    vmax = max(float(d.max()) for d in densities)
    norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    coast = _coastlines()
    fig, axes = plt.subplots(2, len(clouds), figsize=(4 * len(clouds), 6.2),
                             subplot_kw={"projection": "mollweide"},
                             layout="constrained", squeeze=False)
    for j, ((name, cloud), density) in enumerate(zip(clouds.items(), densities)):
        lat, lon = latitude_longitude(cloud)
        axes[0, j].scatter(_numpy(lon), _numpy(lat), s=2, alpha=.55)
        _map_frame(axes[0, j], coast)
        axes[0, j].set_title(name)
        _density_panel(axes[1, j], density, (lon_edges, lat_edges),
                       norm, coast, f"{name} density")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="YlGnBu"), ax=axes[1],
                 orientation="horizontal", shrink=.55, label="Density / steradian")
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
