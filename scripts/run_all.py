"""Run the experiments and store the results in data/results.pkl (~1 minute).

    python scripts/run_all.py [data_dir]
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gw4d import experiments as E  # noqa: E402


def main(out=ROOT / "data"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for name, fn in (("plane_checks", E.exp_plane_checks), ("plane_rings", E.exp_plane_rings),
                     ("binary", E.exp_binary), ("ringdown", E.exp_ringdown),
                     ("kinks", E.exp_kinks), ("rays", E.exp_rays)):
        res[name] = fn()
        print(f"{name:13s} {time.time() - t0:6.1f} s", flush=True)
    with open(out / "results.pkl", "wb") as fh:
        pickle.dump(res, fh)
    for row in res["plane_checks"]:
        print(row)
    print("ringdown fit M omega =", res["ringdown"]["omega"], " (Leaver:", E.QNM_L2, ")")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
