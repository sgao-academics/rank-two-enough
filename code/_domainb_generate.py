"""Generate the second task domain at scale.

Domain B is the same simulator, same sampler, same expert, same K/H rule -- only
the factor ranges and the obstacle geometry differ:

    factor            domain A                 domain B (B_heavy)
    mass              0.030 - 0.080            0.080 - 0.140   (2x)
    friction          0.60  - 1.10             0.35  - 0.70    (slips)
    target radius     +-0.13                   +-0.17          (30% further)
    distractor        own quadrant, ~0.14 off   on one flank, ~0.15 off
    half_size         0.016 - 0.024            0.016 - 0.024   (unchanged, see note)

half_size is held fixed on purpose: the scripted expert aims 0.030 m from the
object centre while contact happens at half_size + 0.012, so the aim point only
works over the range domain A already uses. Widening it would silently make the
expert miss, which the adapter's own comments record as the bug that once made
mass, friction and half_size causally inert.

Cache key carries the domain tag. A dataset generated with the wrong factor ranges
is worse than a missing one: every number computed on it looks valid.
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

# NOTE: stdout is reconfigured inside main(), not here. This module defines
# make_factors, which the pre-flight check imports; wrapping sys.stdout at import
# time would replace (and then close) the caller's stream.
DOMAIN = "B_heavy"
DATA = os.path.join(ROOT, "data", "domainB")
PROGRESS = os.path.join(ROOT, "logs", "domainB_progress.log")
EPISODES = 96
T_STEPS = 15
K = 5

CONFIGS = {
    "m3": dict(H=6, plan_len=3, sigma=0.8),
    "H4": dict(H=4, plan_len=3, sigma=0.8),
    "H8": dict(H=8, plan_len=3, sigma=0.8),
}
# tail shares: m3 3/6, H4 1/4, H8 5/8 -- the same three horizons the paper reports

DOMAIN_SPEC = dict(mass=(0.080, 0.140), friction=(0.35, 0.70),
                   reach=0.170, dis=0.150)
QUAD = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))


def make_factors(rng: np.random.Generator, i: int) -> dict:
    """Target quadrant x distractor quadrant -- the SAME 4x4 template structure as
    domain A, with different ranges.

    This matters more than it looks. Tying the distractor quadrant to the target
    quadrant (an earlier version put the distractor on one flank of the target)
    collapses the template set from 16 to 4, and the split is template-level:
    with 4 templates the splitter has to hand out train=2, val=1, test=1, so the
    training set falls from 990 decision rows to 720 and every test row comes from
    a single template. Any domain-A vs domain-B difference then mixes a change of
    dynamics with a change of training size, which is exactly the confound this
    second domain is supposed to rule out.
    """
    tq = QUAD[i % len(QUAD)]
    dq = QUAD[(i // len(QUAD)) % len(QUAD)]
    jit = lambda s: float(rng.uniform(-s, s))  # noqa: E731
    r, d = float(DOMAIN_SPEC["reach"]), float(DOMAIN_SPEC["dis"])
    return {
        "mass": float(rng.uniform(*DOMAIN_SPEC["mass"])),
        "half_size": float(rng.uniform(0.016, 0.024)),
        "friction": float(rng.uniform(*DOMAIN_SPEC["friction"])),
        "target_xy": (tq[0] * r + jit(0.012), tq[1] * (r * 0.85) + jit(0.012)),
        "distractor_xy": (dq[0] * d + jit(0.010), dq[1] * d * 0.7 + jit(0.010)),
    }


def _say(msg: str) -> None:
    line = "%s  %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(os.path.dirname(PROGRESS), exist_ok=True)
    with io.open(PROGRESS, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def ds_path(cfg: str, seed: int) -> str:
    return os.path.join(DATA, "ds_%s_s%02d_e%d.json" % (cfg, seed, EPISODES))


def ensure(cfg_name: str, seed: int, *, force: bool = False) -> tuple:
    import mujoco_adapter as MU

    p = ds_path(cfg_name, seed)
    c = CONFIGS[cfg_name]
    if os.path.exists(p) and not force:
        try:
            meta = json.load(io.open(p, encoding="utf-8"))["meta"]
            cache = meta.get("cache", {})
            ok = (cache.get("domain") == DOMAIN
                  and meta.get("decision_unit") == "plan"
                  and int(meta.get("H", -1)) == c["H"]
                  and int(meta.get("plan_len", -1)) == c["plan_len"]
                  and int(meta.get("K", -1)) == K
                  and len(meta.get("domain_spec", {}) or {}) > 0)
            if ok:
                return p, 0.0, False
            _say("CACHE MISMATCH %s: regenerating" % os.path.basename(p))
        except Exception:                                    # noqa: BLE001
            _say("CACHE UNREADABLE %s: regenerating" % os.path.basename(p))

    t0 = time.time()
    rng = np.random.default_rng(seed)
    factors = [make_factors(rng, i) for i in range(EPISODES)]
    ids = ["%s_%s_%03d" % (DOMAIN, seed, i) for i in range(EPISODES)]
    scfg = S.SamplerConfig(K=K, H=c["H"], plan_len=c["plan_len"], T=T_STEPS,
                           seed=seed, proposal_sigma=c["sigma"],
                           control_substeps=50)
    adapter = MU.MuJoCoPush3D(substeps=scfg.control_substeps)
    ds = S.generate(adapter, factors, cfg=scfg, ids=ids)
    ds["meta"]["cache"] = {"domain": DOMAIN, "episodes": EPISODES,
                           "dataset_seed": seed, "config_name": cfg_name}
    ds["meta"]["domain_spec"] = {k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in DOMAIN_SPEC.items()}
    ds["meta"]["plan_content"] = S.horizon_collapse(ds, "C")

    os.makedirs(DATA, exist_ok=True)
    tmp = p + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as fh:
        json.dump(ds, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return p, time.time() - t0, True


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                   # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(12)))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    spec = M.load_spec()
    if int(spec["candidate_set"]["K_primary"]) != K:
        raise SystemExit("K mismatch with frozen spec")

    t0 = time.time()
    n_gen = n_skip = n_err = 0
    for cfg in args.configs:
        if cfg not in CONFIGS:
            _say("unknown config %r" % cfg)
            return 2
        for seed in args.seeds:
            try:
                p, secs, gen = ensure(cfg, seed, force=args.force)
                n_gen += int(gen)
                n_skip += int(not gen)
                _say("dataset %-3s s%02d %s %.1fs %s"
                     % (cfg, seed, "GEN " if gen else "cached", secs,
                        os.path.basename(p)))
            except Exception as exc:                          # noqa: BLE001
                n_err += 1
                _say("ERROR %s s%02d %s: %s" % (cfg, seed, type(exc).__name__, exc))
    _say("done: %d generated, %d cached, %d errors, %.1f min"
         % (n_gen, n_skip, n_err, (time.time() - t0) / 60.0))
    return 0 if n_err == 0 else 1


if __name__ == "__main__":      # required: never execute on import
    raise SystemExit(main())
