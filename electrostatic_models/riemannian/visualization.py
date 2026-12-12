"""Plain Matplotlib views of spherical samples and actual paths."""
import numpy as np
import matplotlib.pyplot as plt
from .sphere import latitude_longitude


def _numpy(x):
    return x.detach().cpu().numpy()


def _frame(ax):
    longitude = np.linspace(0, 2 * np.pi, 18)
    polar = np.linspace(0, np.pi, 10)
    xx = np.outer(np.cos(longitude), np.sin(polar))
    yy = np.outer(np.sin(longitude), np.sin(polar))
    zz = np.outer(np.ones_like(longitude), np.cos(polar))
    ax.plot_wireframe(xx, yy, zz, color="0.75", linewidth=.35, alpha=.25)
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
