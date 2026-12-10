# Author: Codex (IIC)
"""Plot recorded depth from the same initial pose and matched, standalone descent outcomes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np


def initial_frame(path):
    with np.load(path / "depth_frames.npz") as d:
        assert d["exposure_s"][0] == 0.0
        return {k: d[k][0] for k in ("origin_xyz_m", "rotation_to_world", "visible_geom_id", "raw_axial_m")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical", type=Path)
    parser.add_argument("corrected", type=Path)
    parser.add_argument("conditions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    old, new = initial_frame(args.historical), initial_frame(args.corrected)
    for key in ("origin_xyz_m","rotation_to_world"):
        np.testing.assert_array_equal(old[key],new[key])
    a,b = old["raw_axial_m"],new["raw_axial_m"]
    common = np.isfinite(a) & np.isfinite(b)
    changed = np.zeros(a.shape, dtype=int)
    changed[common & ((old["visible_geom_id"] != new["visible_geom_id"]) | (a != b))] = 1
    changed[np.isfinite(a) != np.isfinite(b)] = 2
    with args.conditions.open() as f:
        rows = [r for r in csv.DictReader(f) if r["cohort"] == "down"]
    assert len(rows) == 9 and all(r["valid_pairs"] == "10" for r in rows)
    fig = plt.figure(figsize=(10.3, 6.6), constrained_layout=True)
    grid = fig.add_gridspec(2,3,height_ratios=(.82,1))
    depth = plt.get_cmap("viridis").copy()
    depth.set_bad("#bcc0c4")
    ax1, ax2, ax3 = (fig.add_subplot(grid[0,i]) for i in range(3))
    for ax, data, title in ((ax1,a,"Earlier batch rays"),(ax2,b,"Corrected single rays")):
        ax.imshow(data, vmin=.3, vmax=3, cmap=depth,interpolation="nearest")
        ax.set_title(title,fontsize=12)
    ax3.imshow(changed, vmin=0, vmax=2, cmap=ListedColormap(["white","#975121","#0059aa"]), interpolation="nearest")
    ax3.set_title("Differences at the same pose",fontsize=12)
    for ax in (ax1,ax2,ax3):
        ax.add_patch(Rectangle((15.5,17.5),32,18,lw=1.1,linestyle="--",ec="#e23560",fill=False))
        ax.set(xticks=[],yticks=[])
    ax1.set_xlabel("Axial depth 0.3 to 3 m. Grey = invalid.", fontsize=9)
    ax2.set_xlabel("Dashed box = policy crop (32 × 18).", fontsize=9)
    ax3.legend(handles=[Patch(color="#975121",label="Depth / surface"),Patch(color="#0059aa",label="Valid / invalid")],
               loc="upper center",bbox_to_anchor=(.5,0),ncol=2,frameon=False,fontsize=8)
    ax = fig.add_subplot(grid[1,:])
    x = np.arange(len(rows))
    ax.bar(x-.19, [int(r["historical_success"]) for r in rows],width=.36,color="#939ba4",label="Earlier batch rays")
    ax.bar(x+.19, [int(r["scalar_success"]) for r in rows],width=.36,color="#116983",label="Corrected single rays")
    ax.set(xticks=x,xticklabels=[f'{int(r["height_mm"])/10:g}' for r in rows],
           yticks=range(0,11,2),ylim=(0,11),ylabel="Completions / 10 starts",xlabel="Descent riser height (cm)")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.23)
    ax.legend(loc="upper right",frameon=False)
    fig.suptitle("G1-EDU depth and guarded four-step descent",fontsize=16)
    fig.savefig(args.out,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
