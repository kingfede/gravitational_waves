"""Make the figures and animations from data/results.pkl.

    python scripts/make_figures.py [data_dir] [figures_dir]
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gw4d import experiments as E  # noqa: E402
from gw4d import plotting as P  # noqa: E402


def build(data: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with open(data / "results.pkl", "rb") as fh:
        r = pickle.load(fh)
    figs = {"plane_rings": P.fig_plane_rings(r["plane_rings"]),
            "binary": P.fig_binary(r["binary"]),
            "ringdown": P.fig_ringdown(r["ringdown"], E.QNM_L2),
            "kinks": P.fig_kinks(r["kinks"]),
            "rays": P.fig_rays(r["rays"])}
    P.gif_binary(r["binary"], out / "binary_rings.gif")
    P.gif_ringdown(r["ringdown"], out / "ringdown.gif")
    return figs


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
    for name, fig in build(data, out).items():
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
