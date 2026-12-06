"""Generate the primary domain again with actuation noise.

Same factors (domain A ranges, sixteen template cells), same sampler, same expert,
same K/H/T -- only the plant changes: `noise_sigma` metres of error per control
step. Three reasons this is worth the machine time:

  1. it prices the headroom the three quantities have against a non-ideal actuator;
  2. if the tail ladder or the rank turn move under noise, then the benchmark's
     numbers are a property of a noiseless simulator and should be read that way;
  3. it is the cheapest way to ask whether the *task* or the *control* is doing the
     work, since noise attacks exactly the part the expert's plan relies on.

Directories are per level (`data/noise_s<mm>`) so a level can be regenerated
alone, and the cache key carries the level tag: a dataset generated at the wrong
sigma is worse than a missing one, because every number computed on it looks valid.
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
import sampler as S          # noqa: E402
from run_pilot import make_factors   # noqa: E402

LEVELS = {           # tag -> metres of error per control step (0.008 m = one step)
    "s05": 0.0005,
    "s10": 0.0010,
    "s25": 0.0020,
}
EPISODES = 96
T_STEPS = 15
K = 5
CONFIGS = {
    "m3": dict(H=6, plan_len=3, sigma=0.8),
    "H4": dict(H=4, plan_len=3, sigma=0.8),
    "H8": dict(H=8, plan_len=3, sigma=0.8),
}


def data_dir(level: str) -> str:
    return os.path.join(ROOT, "data", "noise_%s" % level)


def ds_path(level: str, cfg: str, seed: int) -> str:
    return os.path.join(data_dir(level), "ds_%s_s%02d_e%d.json" % (cfg, seed, EPISODES))


def _say(msg: str) -> None:
    line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    p = os.path.join(ROOT, "logs", "noise_progress.log")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with io.open(p, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def ensure(level: str, cfg_name: str, seed: int, *, force: bool = False):
    import noisy_adapter as NA

    sig = LEVELS[level]
    p = ds_path(level, cfg_name, seed)
    c = CONFIGS[cfg_name]
    tag = "N_%s" % level
    if os.path.exists(p) and not force:
        try:
            meta = json.load(io.open(p, encoding="utf-8"))["meta"]
            cache = meta.get("cache", {})
            ok = (cache.get("domain") == tag
                  and abs(float(meta.get("noise_sigma", -1.0)) - sig) < 1e-12
                  and meta.get("decision_unit") == "plan"
                  and int(meta.get("H", -1)) == c["H"]
                  and int(meta.get("plan_len", -1)) == c["plan_len"]
                  and int(meta.get("K", -1)) == K)
            if ok:
                return p, 0.0, False
            _say("CACHE MISMATCH %s: regenerating" % os.path.basename(p))
        except Exception:                                    # noqa: BLE001
            _say("CACHE UNREADABLE %s: regenerating" % os.path.basename(p))

    t0 = time.time()
    rng = np.random.default_rng(seed)
    factors = [make_factors(rng, i) for i in range(EPISODES)]
    ids = ["%s_%s_%03d" % (tag, seed, i) for i in range(EPISODES)]
    scfg = S.SamplerConfig(K=K, H=c["H"], plan_len=c["plan_len"], T=T_STEPS,
                           seed=seed, proposal_sigma=c["sigma"],
                           control_substeps=50)
    adapter = NA.NoisyPush3D(noise_sigma=sig, noise_seed=seed,
                             substeps=scfg.control_substeps)
    ds = S.generate(adapter, factors, cfg=scfg, ids=ids)
    ds["meta"]["noise_sigma"] = sig
    ds["meta"]["cache"] = {"domain": tag, "episodes": EPISODES,
                           "dataset_seed": seed, "config_name": cfg_name}
    ds["meta"]["plan_content"] = S.horizon_collapse(ds, "C")

    d = data_dir(level)
    os.makedirs(d, exist_ok=True)
    tmp = p + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as fh:
        json.dump(ds, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return p, time.time() - t0, True


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                        # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="*", default=list(LEVELS))
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(12)))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    spec = M.load_spec()
    if int(spec["candidate_set"]["K_primary"]) != K:
        raise SystemExit("K mismatch with frozen spec")

    t0 = time.time()
    n_gen = n_skip = n_err = 0
    for level in args.levels:
        if level not in LEVELS:
            _say("unknown level %r" % level)
            return 2
        for cfg in args.configs:
            for seed in args.seeds:
                try:
                    p, secs, gen = ensure(level, cfg, seed, force=args.force)
                    n_gen += int(gen)
                    n_skip += int(not gen)
                    _say("%s %-3s s%02d %s %.1fs" % (level, cfg, seed,
                                                     "GEN " if gen else "cached", secs))
                except Exception as exc:                     # noqa: BLE001
                    n_err += 1
                    _say("ERROR %s %s s%02d %s: %s" % (level, cfg, seed,
                                                       type(exc).__name__, exc))
    _say("done: %d generated, %d cached, %d errors, %.1f min"
         % (n_gen, n_skip, n_err, (time.time() - t0) / 60.0))
    return 0 if n_err == 0 else 1


if __name__ == "__main__":      # required: never execute on import
    raise SystemExit(main())
