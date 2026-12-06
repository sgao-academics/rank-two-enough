"""Measure the three quantities of the paper on the second task domain.

The paper's three quantities, and how each is obtained here -- identical code, only
the data directory differs:

  1. tail share  ->  the H-m ladder. `task_diagnostics.diagnose` gives scalar_r2
                     (what one aligned-push scalar explains), full_r2 (what the
                     structural block explains) and their difference, which is the
                     "gain" the ceiling is written from.
  2. interaction rank -> two readings. `eff_rank` from the diagnostics, and the
                     DAR rank curve with the rank SELECTED ON VALIDATION (the same
                     protocol as domain A, so a different selected rank is a real
                     difference and not a grid artefact).
  3. zero-parameter floor -> DAR of G0b (summed aligned push) and G1 (global
                     direction), which have no fitted parameters at all.

Nothing here is domain specific: if a line of code had to change for domain B, the
result would be about the code, not about the procedure.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from statistics import mean, stdev

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CODE, os.pardir))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import metrics as M          # noqa: E402
import predictors as P       # noqa: E402
import report as R           # noqa: E402
import split as SP           # noqa: E402
import task_diagnostics as TD  # noqa: E402
from lowrank_bilinear import LowRankBilinear   # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace", line_buffering=True)

# The data directory is a flag, not a constant: the domain-A control must run
# through the SAME diagnostics code, or a difference between domains could be a
# difference between two implementations.
DATA = os.path.join(ROOT, "data", "domainB")
REF = [("G0b summed aligned push", lambda: P.HeuristicAlignedSum()),
       ("G1 global direction", lambda: P.GlobalDirection()),
       ("B1 bet-on-expert", lambda: P.FactualWins()),
       ("M1 L3 a0.1", lambda: P.StructuredPlan(level=3, alpha=0.1)),
       ("B4 ridge poly2", lambda: P.RidgePoly(alpha=1.0))]


def ds_path(cfg: str, seed: int, data_dir: str) -> str:
    return os.path.join(data_dir, "ds_%s_s%02d_e96.json" % (cfg, seed))


def dar_of(pred, ds, tr, te, spec, eps):
    res = P.evaluate_predictor(pred, ds, convention="C", train_ids=tr,
                               test_ids=te, spec=spec, eps=eps, n_boot=0)
    return float(R.summarize(res["report"], res["name"])["dar"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["m3", "H4", "H8"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(12)))
    ap.add_argument("--splits", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--ranks", nargs="+", type=int, default=list(range(1, 10)))
    ap.add_argument("--diag-configs", nargs="+", default=["m3", "H4", "H8"])
    ap.add_argument("--out", default="domainb_eval.json")
    ap.add_argument("--data-dir", default=DATA,
                    help="override the dataset directory (domain-A control runs)")
    ap.add_argument("--tag", default="B_heavy")
    ap.add_argument("--skip-dar", action="store_true",
                    help="diagnostics only (the domain-A control needs just those)")
    args = ap.parse_args(argv)
    data_dir = args.data_dir

    spec = M.load_spec()
    eps = float(spec["noise_floor"]["deterministic_fallback"])
    plan_len = 3

    t0 = time.time()
    diag = {}
    # -- part 1: task diagnostics (a property of the data, one split is enough) --
    for cfg in args.diag_configs:
        for seed in args.seeds:
            p = ds_path(cfg, seed, data_dir)
            if not os.path.exists(p):
                continue
            ds = json.load(io.open(p, encoding="utf-8"))
            rows = SP.assign(ds["episodes"], seed=0)
            ids: dict = {"train": [], "val": [], "test": []}
            for r in rows:
                ids[r["split"]].append(r["episode_id"])
            d = TD.diagnose(ds, conv="C", splits=ids)
            H = int(ds["meta"]["H"])
            key = "%s|s%02d" % (cfg, seed)
            diag[key] = dict(H=H, m=plan_len, tail_pct=100.0 * (H - plan_len) / H,
                             **{k: d[k] for k in (
                                 "scalar_r2", "full_r2", "full_minus_scalar",
                                 "eff_rank", "n_dev_features", "top_eig_share",
                                 "degenerate_frac_test", "order_pairs_n",
                                 "order_pairs_frac")})
            print("  diag %-3s s%02d tail=%4.1f%% scalarR2=%.3f gain=%+.4f "
                  "eff_rank=%.2f" % (cfg, seed, diag[key]["tail_pct"],
                                     d["scalar_r2"], d["full_minus_scalar"],
                                     d["eff_rank"]), flush=True)

    # -- part 2: DAR, rank selected on validation, defaults reported ------------
    acc_test, acc_val, curve, chosen = {}, {}, {}, {}
    n_cells = 0
    for cfg in ([] if args.skip_dar else args.configs):
        for seed in args.seeds:
            p = ds_path(cfg, seed, data_dir)
            if not os.path.exists(p):
                continue
            ds = json.load(io.open(p, encoding="utf-8"))
            for sp in args.splits:
                rows = SP.assign(ds["episodes"], seed=sp)
                ids = {"train": [], "val": [], "test": []}
                for r in rows:
                    ids[r["split"]].append(r["episode_id"])
                if not (ids["train"] and ids["val"] and ids["test"]):
                    continue

                best = None
                for r in args.ranks:
                    v = dar_of(LowRankBilinear(rank=r, alpha=1.0, n_iter=8,
                                               seed=0, init="svd",
                                               plan_quad=True),
                               ds, ids["train"], ids["val"], spec, eps)
                    acc_val.setdefault("%s|r%d" % (cfg, r), []).append(v)
                    if best is None or v > best[0]:
                        best = (v, r)
                _v, r_star = best
                chosen.setdefault("%s|r%d" % (cfg, r_star), 0)
                chosen["%s|r%d" % (cfg, r_star)] += 1

                acc_test.setdefault("%s|LRB(val) r%d" % (cfg, r_star), []).append(
                    dar_of(LowRankBilinear(rank=r_star, alpha=1.0, n_iter=8,
                                           seed=0, init="svd", plan_quad=True),
                           ds, ids["train"], ids["test"], spec, eps))

                for r in args.ranks:
                    curve.setdefault("%s|r%d" % (cfg, r), []).append(
                        dar_of(LowRankBilinear(rank=r, alpha=1.0, n_iter=8,
                                               seed=0, init="svd", plan_quad=True),
                               ds, ids["train"], ids["test"], spec, eps))
                for label, fac in REF:
                    acc_test.setdefault("%s|%s" % (cfg, label), []).append(
                        dar_of(fac(), ds, ids["train"], ids["test"], spec, eps))
                n_cells += 1
            print("  dar  %-3s s%02d  %.0fs" % (cfg, seed, time.time() - t0),
                  flush=True)

    def _summ(v):
        return [mean(v), stdev(v) if len(v) > 1 else 0.0, len(v)]

    # -- printed summary -------------------------------------------------------
    print("\n" + "=" * 78)
    print("domain B: tail share ladder (diagnostics, mean over seeds)")
    print("=" * 78)
    print("  %-4s %7s %9s %9s %9s %9s %8s"
          % ("cfg", "tail%", "scalarR2", "fullR2", "gain", "eff_rank", "order%"))
    for cfg in args.diag_configs:
        cells = [v for k, v in diag.items() if k.startswith(cfg + "|")]
        if not cells:
            continue
        print("  %-4s %7.1f %9.4f %9.4f %+9.4f %9.2f %8.1f"
              % (cfg, mean([c["tail_pct"] for c in cells]),
                 mean([c["scalar_r2"] for c in cells]),
                 mean([c["full_r2"] for c in cells]),
                 mean([c["full_minus_scalar"] for c in cells]),
                 mean([c["eff_rank"] for c in cells]),
                 100.0 * mean([c["order_pairs_frac"] for c in cells])))

    print("\n" + "=" * 78)
    print("domain B: rank selected on validation (m3 / H4 / H8 apart)")
    print("=" * 78)
    for cfg in args.configs:
        ch = {k: v for k, v in chosen.items() if k.startswith(cfg + "|")}
        tot = sum(ch.values())
        if not tot:
            continue
        print("  %-4s  %s" % (cfg, "  ".join("r%d:%d" % (int(k.split("r")[-1]), v)
                                             for k, v in sorted(ch.items()))))

    print("\n" + "=" * 78)
    print("domain B: test DAR (convention C), mean over cells")
    print("=" * 78)
    print("  %-28s %8s %8s %6s" % ("model", "DAR", "sd", "n"))
    for label in sorted(acc_test):
        v = acc_test[label]
        print("  %-28s %8.4f %8.4f %6d"
              % (label, mean(v), stdev(v) if len(v) > 1 else 0.0, len(v)))

    print("\n" + "=" * 78)
    print("domain B: rank curve on test (alpha=1.0)")
    print("=" * 78)
    for cfg in args.configs:
        vals = []
        for r in args.ranks:
            v = curve.get("%s|r%d" % (cfg, r))
            vals.append(mean(v) if v else float("nan"))
        if any(v == v for v in vals):
            print("  %-4s %s" % (cfg, " ".join("%7.4f" % x for x in vals)))

    out = {
        # args.tag, not a literal: the domain-A control runs this same script with
        # --data-dir, and a file labelled B_heavy while holding A rows is the kind
        # of provenance slip that costs a reader an afternoon.
        "domain": args.tag, "cells": n_cells,
        "diag": diag,
        "chosen": chosen,
        "test": {k: _summ(v) for k, v in acc_test.items()},
        "val": {k: _summ(v) for k, v in acc_val.items()},
        "rank_curve": {k: _summ(v) for k, v in curve.items()},
    }
    dst = os.path.join(ROOT, "logs", args.out)
    with io.open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote %s  (%d cells, %.0fs)" % (dst, n_cells, time.time() - t0))
    return 0


if __name__ == "__main__":      # required: never execute on import
    raise SystemExit(main())
