"""Side-by-side statistics for domain A (on disk) and the smoke runs of domain B.

Why: a second domain is only a second domain if the numbers behind every Delta
actually move. Comparing the medians of the within-step Y spread, the potential
travel per episode, and the plan content says whether B is a different task or
the same task wearing different factor ranges.
"""

from __future__ import annotations

import glob
import io
import json
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CODE, os.pardir))
sys.path.insert(0, CODE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import metrics as M          # noqa: E402
import sampler as S          # noqa: E402


def stats_of(ds: dict) -> dict:
    spreads, travels, degen, n = [], [], 0, 0
    for ep in ds["episodes"]:
        phis = [st["phi_start"] for st in ep["steps"]]
        travels.append(max(phis) - min(phis))
        for st in ep["steps"]:
            spreads.append(float(np.ptp(np.asarray(st["y_C"], dtype=np.float64))))
            degen += int(bool(st["degenerate_C"]))
            n += 1
    # between-step movement of the factual potential: the scale a "gain" is read
    # against, independent of how far the arms are spread
    step_diffs = []
    for ep in ds["episodes"]:
        phis = [st["phi_start"] for st in ep["steps"]]
        step_diffs.extend(np.abs(np.diff(phis)).tolist())
    hz = S.horizon_collapse(ds, "C")
    return {
        "episodes": len(ds["episodes"]),
        "phi_ref": float(ds["meta"]["phi_ref"]),
        "spread_med": float(np.median(spreads)),
        "spread_p10": float(np.percentile(spreads, 10)),
        "spread_p90": float(np.percentile(spreads, 90)),
        "travel_med": float(np.median(travels)),
        "stepdiff_med": float(np.median(step_diffs)),
        "degen": degen / float(max(n, 1)),
        "plan_rho": float(hz["rho_mean"]),
        "plan_ident": float(hz["identical_ranking_rate"]),
    }


def show(tag: str, d: dict) -> None:
    print("%-22s ep=%-4d phi_ref=%.4f  spread=%.4f [%.4f,%.4f]  travel=%.4f  "
          "step=%.5f  degen=%.3f  rho=%.3f ident=%.2f"
          % (tag, d["episodes"], d["phi_ref"], d["spread_med"], d["spread_p10"],
             d["spread_p90"], d["travel_med"], d["stepdiff_med"], d["degen"],
             d["plan_rho"], d["plan_ident"]))


def main() -> int:
    print("domain A (96 episodes, primary config m3):")
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "suite", "scene2_spec13",
                                          "ds_m3_s0*_e96.json")))[:4]:
        ds = json.load(io.open(p, encoding="utf-8"))
        show(os.path.basename(p).replace("ds_", "").replace(".json", ""), stats_of(ds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
