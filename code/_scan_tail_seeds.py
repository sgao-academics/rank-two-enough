# -*- coding: utf-8 -*-
"""Seed replication of the tail ladder: same sweep as `_scan_tail.py`, seeds 0..2.

The single-draw ladder gives seven points and one fit; a reviewer is entitled to ask
whether the line survives a redraw of the data. This reruns the same seven horizons on
three dataset draws and reports, per horizon, the spread of the two quantities the
paper treats as a law. The seed is not a nuisance here: it is the only source of
variation the sweep otherwise lacks, since plan length and horizon are fixed by design.

Cached per (H, seed). Resumable: an existing file is loaded, not regenerated.
Writes `tail_scan_seeds.csv` beside the single-draw CSV.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
OUT = os.path.join(ROOT, "logs", "tail_scan")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "progress_seeds.log")


def say(msg: str) -> None:
    line = msg.rstrip()
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    import mujoco_adapter as MU       # noqa: E402
    import sampler as S               # noqa: E402
    import split as SP                # noqa: E402
    import task_diagnostics as TD     # noqa: E402
    from run_pilot import make_factors  # noqa: E402

    seeds = [0, 1, 2]
    horizons = list(range(4, 11))
    say("tail ladder seed replication: m=3, T=15, K=5, sigma=0.8, 96 episodes, "
        "seeds %s, H=%d..%d" % (seeds, horizons[0], horizons[-1]))

    rows = []
    for H in horizons:
        for seed in seeds:
            tag = "ds_H%02d_m3_s%02d.json" % (H, seed)
            path = os.path.join(OUT, tag)
            # The single-draw file already on disk IS seed 0; reuse it rather than
            # regenerating and hoping the sampler is deterministic across edits.
            legacy = os.path.join(OUT, "ds_H%02d_m3.json" % H)
            if seed == 0 and not os.path.exists(path) and os.path.exists(legacy):
                ds = S.load(legacy)
                say("H=%2d s%02d  cached(legacy)" % (H, seed))
            elif os.path.exists(path):
                ds = S.load(path)
                say("H=%2d s%02d  cached" % (H, seed))
            else:
                rng = np.random.default_rng(seed)
                factors = [make_factors(rng, i) for i in range(96)]
                ids = ["s%02d_%03d" % (seed, i) for i in range(96)]
                cfg = S.SamplerConfig(K=5, H=H, plan_len=3, T=15, seed=seed,
                                      proposal_sigma=0.8, control_substeps=50)
                adapter = MU.MuJoCoPush3D(substeps=cfg.control_substeps)
                ds = S.generate(adapter, factors, cfg=cfg, ids=ids)
                ds["meta"]["cache"] = {"scene_tag": "tail_scan_seeds", "H": H,
                                       "plan_len": 3, "episodes": 96,
                                       "dataset_seed": seed}
                S.save(ds, path)
                say("H=%2d s%02d  GEN" % (H, seed))

            rows_s = SP.assign(ds["episodes"], seed=0)
            ids_by: dict[str, list] = {"train": [], "val": [], "test": []}
            for r in rows_s:
                ids_by[r["split"]].append(r["episode_id"])
            d = TD.diagnose(ds, conv="C", splits=ids_by)
            tail = 100.0 * (H - 3) / H
            rows.append(dict(H=H, seed=seed, m=3, tail_pct=tail,
                             scalar_r2=d["scalar_r2"], full_r2=d["full_r2"],
                             gain=d["full_minus_scalar"], eff_rank=d["eff_rank"]))
            say("H=%2d s%02d tail=%5.1f%%  scalarR2=%.4f  fullR2=%.4f  gain=%+.4f"
                % (H, seed, tail, d["scalar_r2"], d["full_r2"],
                   d["full_minus_scalar"]))

    csv = os.path.join(OUT, "tail_scan_seeds.csv")
    cols = list(rows[0].keys())
    with open(csv, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join("%.6g" % r[c] if isinstance(r[c], float) else str(r[c])
                              for c in cols) + "\n")
    say("wrote %s" % csv)

    # Per-horizon spread and the slope refitted on the seed means.
    say("")
    say("%-4s %-6s %9s %9s %9s %9s" % ("H", "tail%", "gain_mean", "gain_sd",
                                       "scal_mean", "scal_sd"))
    g_mean, s_mean, tails = [], [], []
    for H in horizons:
        sel = [r for r in rows if r["H"] == H]
        g = np.array([r["gain"] for r in sel])
        s = np.array([r["scalar_r2"] for r in sel])
        g_mean.append(g.mean())
        s_mean.append(s.mean())
        tails.append(sel[0]["tail_pct"])
        say("%-4d %-6.1f %9.4f %9.4f %9.4f %9.4f"
            % (H, sel[0]["tail_pct"], g.mean(), g.std(ddof=1) if len(g) > 1 else 0.0,
               s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0))

    t = np.array(tails)
    odds = t / (100.0 - t)
    A = np.column_stack([odds, np.ones_like(odds)])
    coef, *_ = np.linalg.lstsq(A, np.array(g_mean), rcond=None)
    pred = A @ coef
    r2 = 1 - ((np.array(g_mean) - pred) ** 2).sum() / ((np.array(g_mean) - np.mean(g_mean)) ** 2).sum()
    say("")
    say("fit on seed means: gain = %.5f * t/(1-t) + %.5f   R2=%.4f"
        % (coef[0], coef[1], r2))

    # leave-one-horizon-out, the same diagnostic the paper quotes for the single draw
    loo = []
    for i in range(len(t)):
        keep = np.arange(len(t)) != i
        c, *_ = np.linalg.lstsq(A[keep], np.array(g_mean)[keep], rcond=None)
        loo.append(g_mean[i] - (A[i] @ c))
    ss_res = float(np.sum(np.array(loo) ** 2))
    ss_tot = float(np.sum((np.array(g_mean) - np.mean(g_mean)) ** 2))
    say("leave-one-out R2 (seed means): %.4f" % (1 - ss_res / ss_tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
