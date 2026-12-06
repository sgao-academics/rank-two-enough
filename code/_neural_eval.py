"""Fit the neural ranker on every evaluation cell the paper scores.

Cells: three horizons x twelve dataset seeds x five template partitions = 180, the
same tally Table 4 (`rank curve`) and the paired comparisons use, so the numbers land
in the same table without a conversion.

Writes logs/neural_eval.json:
    test  : {model|cfg: [mean, sd, n]}
    per_cell : one row per cell, with every model's DAR on it (for paired differences)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(CODE, os.pardir))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import metrics as M          # noqa: E402
import predictors as P       # noqa: E402
import report as R           # noqa: E402
import split as SP           # noqa: E402
from neural_predictor import PlanMLP    # noqa: E402

CONFIGS = ("m3", "H4", "H8")
DATA = os.path.join(ROOT, "data", "suite", "scene2_spec13")


def ds_path(cfg: str, seed: int) -> str:
    return os.path.join(DATA, "ds_%s_s%02d_e96.json" % (cfg, seed))


MODELS = {
    "mlp-8": dict(hidden=(8,), tag="MLP matched"),
    "mlp-32": dict(hidden=(32,), tag="MLP 32"),
    "mlp-64x64": dict(hidden=(64, 64), tag="MLP wide"),
    "mlp-128x2": dict(hidden=(128, 128), tag="MLP wider"),
}


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                        # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(12)))
    ap.add_argument("--splits", nargs="*", type=int, default=list(range(5)))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--device", default="",
                    help="cpu | cuda | empty for auto")
    ap.add_argument("--out", default="neural_eval.json")
    args = ap.parse_args(argv)

    spec = M.load_spec()
    eps = float(spec["noise_floor"]["deterministic_fallback"])
    acc: dict = {}
    per_cell = []
    n_params: dict = {}
    t0 = time.time()

    for cfg in args.configs:
        for seed in args.seeds:
            p = ds_path(cfg, seed)
            if not os.path.exists(p):
                print("  missing", p, flush=True)
                continue
            ds = json.load(io.open(p, encoding="utf-8"))
            for sp in args.splits:
                rows = SP.assign(ds["episodes"], seed=sp)
                ids = {"train": [], "val": [], "test": []}
                for r in rows:
                    ids[r["split"]].append(r["episode_id"])
                cell = {"cfg": cfg, "seed": seed, "split": sp}
                for key in args.models:
                    kw = dict(MODELS[key])
                    tag = kw.pop("tag")
                    pred = PlanMLP(seed=1000 * seed + sp, epochs=args.epochs,
                                   tag=tag, device=(args.device or None), **kw)
                    res = P.evaluate_predictor(pred, ds, convention="C",
                                               train_ids=ids["train"],
                                               test_ids=ids["test"], spec=spec,
                                               eps=eps, n_boot=0)
                    dar = float(R.summarize(res["report"], res["name"])["dar"])
                    acc.setdefault("%s|%s" % (key, cfg), []).append(dar)
                    cell[key] = dar
                    if pred.n_params > 0:
                        n_params[key] = pred.n_params
                per_cell.append(cell)
            print("  %-3s s%02d  %4.0fs  %d cells" % (cfg, seed, time.time() - t0,
                                                     len(per_cell)), flush=True)

    def summ(v):
        return [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                len(v)]

    out = {"models": args.models, "n_params": n_params,
           "test": {k: summ(v) for k, v in acc.items()}, "per_cell": per_cell}
    dst = os.path.join(ROOT, "logs", args.out)
    with io.open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    print("\n%-22s %6s %8s %8s %6s" % ("model", "params", "DAR", "sd", "cells"))
    for key in args.models:
        vals = [v for k, v in acc.items() if k.startswith(key + "|")]
        allv = [x for g in vals for x in g]
        print("%-22s %6s %8.4f %8.4f %6d"
              % (key, n_params.get(key, "?"), float(np.mean(allv)),
                 float(np.std(allv, ddof=1)), len(allv)))
    print("\nwrote %s  (%.0f min)" % (dst, (time.time() - t0) / 60.0))
    return 0


if __name__ == "__main__":      # required: never execute on import
    raise SystemExit(main())
