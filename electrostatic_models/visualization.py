"""Default Matplotlib plots including actual destination markers."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from .utils import npy


def scatter(ax, x, title, color="C0", lim=3.5):
    a = npy(x); finite = np.isfinite(a).all(axis=1)
    ax.scatter(*a[finite].T,s=5,alpha=.65,color=color,linewidths=0)
    ax.set(title=title,xlabel="$x_1$",ylabel="$x_2$",xlim=(-lim,lim),ylim=(-lim,lim))
    ax.set_aspect("equal",adjustable="box")
    outside = (~finite | (np.abs(a)>lim).any(1)).sum()
    if outside: ax.text(.02,.02,f"{outside} outside view / invalid",transform=ax.transAxes,fontsize=8)


def plot_paths(paths,source_cloud,target_cloud,title,lim=3.5,n=50,save_path=None,
               path_colors=None,color_labels=None):
    a=npy(paths[:n]); p=npy(source_cloud); q=npy(target_cloud)
    z0,z1=float(a[0,0,2]),float(a[0,-1,2])
    fig=plt.figure(figsize=(8,5.7)); ax=fig.add_subplot(projection="3d", computed_zorder=False)
    ax.scatter(np.full(len(p),z0),p[:,0],p[:,1],s=5,c="C0",alpha=.2,
               depthshade=False,zorder=1,label="Source cloud")
    ax.scatter(np.full(len(q),z1),q[:,0],q[:,1],s=5,c="C1",alpha=.22,
               depthshade=False,zorder=1,label="Target reference")
    colors = None if path_colors is None else np.asarray(path_colors)[:len(a)]
    if colors is not None and len(colors) != len(a):
        raise ValueError("one color is required per displayed path")
    for i,path in enumerate(a):
        ax.plot(path[:,2],path[:,0],path[:,1],
                c="0.35" if colors is None else colors[i],lw=.8,alpha=.55,zorder=2)
    if colors is None:
        ax.scatter(a[:,0,2],a[:,0,0],a[:,0,1],s=16,c="C0",depthshade=False,
                   zorder=3,label="Trajectory starts")
        ax.scatter(a[:,-1,2],a[:,-1,0],a[:,-1,1],s=16,c="k",depthshade=False,
                   zorder=4,label="Destinations")
    else:
        for j,color in enumerate(np.unique(colors)):
            subset = a[colors == color]
            ax.scatter(subset[:,0,2],subset[:,0,0],subset[:,0,1],s=16,c=color,
                       depthshade=False,zorder=3,
                       label="Trajectory starts" if color_labels is None and j == 0 else None)
            ax.scatter(subset[:,-1,2],subset[:,-1,0],subset[:,-1,1],s=16,c=color,
                       depthshade=False,zorder=4,
                       label=(f"{color_labels[color]} destinations" if color_labels is not None
                              else "Destinations" if j == 0 else None))
    # Count endpoints outside the displayed cube; never filter for the metrics.
    outside=((np.abs(a[:,-1,:2])>lim).any(1)|~np.isfinite(a[:,-1,:2]).all(1)).sum()
    ax.set(title=f"{title} ({outside}/{len(a)} outside)",
           xlabel="$z$",ylabel="$x_1$",zlabel="$x_2$",xlim=sorted((z0,z1)),ylim=(-lim,lim),zlim=(-lim,lim))
    ax.set_box_aspect((1.7,1,1)); ax.view_init(22,-65); ax.legend(fontsize=8,loc="upper left")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show(); plt.close(fig)
