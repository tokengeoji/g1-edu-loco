# Author: Codex (IIC)
"""Plot recorded VGA depth and observed tread-region height maps for two M0 episodes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.captures / "measurements.json").read_text())
    ids = sorted({r["run_id"] for r in summary}, key=lambda k: next(r["design"]["riser_height_m"]
                                                                   for r in summary if r["run_id"] == k))
    fig, axes = plt.subplots(2 * len(ids), 3, figsize=(10, 3.65 * len(ids)), constrained_layout=True)
    colormap = plt.get_cmap("viridis").copy()
    colormap.set_bad("#d7d7d7")
    for i, episode in enumerate(ids):
        for j, name in enumerate(("initial", "approach", "last_accepted")):
            row = next(r for r in summary if r["run_id"] == episode and r["view"] == name)
            folder = args.captures / episode / name
            ax = axes[2*i, j]
            image = ax.imshow(np.load(folder / "depth_m.npy"), cmap=colormap, vmin=.3, vmax=3)
            ax.set_title(f"{row['design']['riser_height_m']*100:g} cm   {name.replace('_', ' ')}   "
                         f"{row['sim_time_s']:.3f} s", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            with np.load(folder / "height_map.npz") as data:
                z = data["measured_z_m"]
                x, y = data["xy_origin_m"]
                d = float(data["cell_size_m"])
                ax = axes[2*i+1, j]
                elev = ax.imshow(z, origin="lower", extent=[x,x+d*z.shape[1],y,y+d*z.shape[0]],
                                 cmap=colormap, vmin=0, vmax=.6, aspect="auto")
                for k in range(1, row["design"]["step_count"]):
                    ax.axvline(x+k*row["design"]["going_m"], color="white", ls=":", lw=.8)
                ax.set_xlabel("World x (m)", fontsize=8)
                if j == 0:
                    ax.set_ylabel("World y (m)", fontsize=8)
                ax.tick_params(labelsize=8)
        fig.colorbar(image, ax=axes[2*i].tolist(), shrink=.82, label="Axial depth (m)")
        fig.colorbar(elev, ax=axes[2*i+1].tolist(), shrink=.82, label="Height (m)")
    fig.suptitle("Front stereo camera at accepted simulation poses\nGray marks missing data. Dotted lines mark designed tread boundaries.")
    fig.savefig(args.png, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
