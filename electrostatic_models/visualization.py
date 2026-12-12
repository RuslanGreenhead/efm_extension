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


def plot_paths(paths,source_cloud,target_cloud,title,lim=3.5,n=50,save_path=None):
    a=npy(paths[:n]); p=npy(source_cloud); q=npy(target_cloud)
    z0,z1=float(a[0,0,2]),float(a[0,-1,2])
    fig=plt.figure(figsize=(8,5.7)); ax=fig.add_subplot(projection="3d")
    ax.scatter(np.full(len(p),z0),p[:,0],p[:,1],s=5,c="C0",alpha=.2,label="Source cloud")
    ax.scatter(np.full(len(q),z1),q[:,0],q[:,1],s=5,c="C1",alpha=.3,label="Target reference")
    for path in a: ax.plot(path[:,2],path[:,0],path[:,1],c="0.35",lw=.8,alpha=.55)
    ax.scatter(a[:,0,2],a[:,0,0],a[:,0,1],s=12,c="C0",depthshade=False,label="Trajectory starts")
    ax.scatter(a[:,-1,2],a[:,-1,0],a[:,-1,1],s=16,c="k",depthshade=False,label="Destinations")
    # Count endpoints outside the displayed cube; never filter for the metrics.
    outside=((np.abs(a[:,-1,:2])>lim).any(1)|~np.isfinite(a[:,-1,:2]).all(1)).sum()
    ax.set(title=f"{title} ({outside}/{len(a)} displayed-path endpoints outside view / invalid)",
           xlabel="$z$",ylabel="$x_1$",zlabel="$x_2$",xlim=sorted((z0,z1)),ylim=(-lim,lim),zlim=(-lim,lim))
    ax.set_box_aspect((1.7,1,1)); ax.view_init(22,-65); ax.legend(fontsize=8,loc="upper left")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.show(); plt.close(fig)
