"""domain B smoke test -- can a second task domain be generated with the SAME code?

Why this file exists
--------------------
Section 5.1 of the paper is titled "The procedure travels, the number does not",
but every number in it comes from one factor distribution: mass 0.030-0.080,
friction 0.60-1.10, targets at +-0.13. That is a claim without a second domain
behind it, and it is the first thing a reviewer will attack.

Before committing 40 minutes of generation time to a full second domain, check the
cheap things that would make the domain useless:

  * does the scripted expert still touch the object at all (phi must move)?
  * is arm 0 still the policy's own sequence (arm0_max_dev <= 1e-5)?
  * is the within-step arm spread the same order of magnitude as domain A
    (~1e-2 in Y units)? If the new domain is two orders smaller, every DAR number
    computed on it is a different kind of measurement and cannot be compared.
  * does the plan still carry multi-step content (one-step ranking not identical
    to the plan ranking)? If not, the H-m ladder is untestable there.

Two candidate variants, both physical changes only -- no code path differs:

  B_heavy   more mass (2x), lower friction (slip), targets 30% further out.
            The object resists; contact time per push is shorter.
  B_light   less mass (1/2), higher friction (grip), targets closer.
            The object over-responds; the plan matters less.

Whichever passes the four checks above is the one that gets generated at scale.
The variant that fails is worth reporting as a boundary of the procedure, so both
are measured rather than only the winner.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import metrics as M          # noqa: E402
import sampler as S          # noqa: E402
import mujoco_adapter as MU  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

VARIANTS = {
    # name       mass lo/hi        friction lo/hi     target radius  distractor radius
    "B_heavy": dict(mass=(0.080, 0.140), friction=(0.35, 0.70), reach=0.170, dis=0.150),
    "B_light": dict(mass=(0.015, 0.035), friction=(0.90, 1.60), reach=0.090, dis=0.100),
}
QUAD = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))


def make_factors(rng: np.random.Generator, i: int, v: dict) -> dict:
    """Same four causal factors as domain A, different ranges.

    half_size is deliberately NOT widened: the scripted expert aims 0.030 m from
    the object centre, and contact happens at half_size + 0.012. Domain A lives at
    0.016-0.024, i.e. 0.028-0.036 -- already straddling the aim point. Pushing that
    range up would put the aim inside the object on every step and turn the factor
    inert, which is the failure the adapter's own comments record.
    """
    q = QUAD[i % len(QUAD)]
    jit = lambda s: float(rng.uniform(-s, s))  # noqa: E731
    r = float(v["reach"])
    d = float(v["dis"])
    return {
        "mass": float(rng.uniform(*v["mass"])),
        "half_size": float(rng.uniform(0.016, 0.024)),
        "friction": float(rng.uniform(*v["friction"])),
        "target_xy": (q[0] * r + jit(0.012), q[1] * (r * 0.85) + jit(0.012)),
        # distractor sits off to one side of the object-target line, close enough
        # to be a real obstacle but outside the initial overlap distance
        "distractor_xy": (q[1] * d + jit(0.010), -q[0] * d * 0.7 + jit(0.010)),
    }


def probe(name: str, v: dict, *, episodes: int = 24, seed: int = 0) -> dict:
    spec = M.load_spec()
    cfg = S.SamplerConfig(K=5, H=6, plan_len=3, T=15, seed=seed,
                          proposal_sigma=0.8, control_substeps=50)
    adapter = MU.MuJoCoPush3D(substeps=cfg.control_substeps)
    rng = np.random.default_rng(seed)
    factors = [make_factors(rng, i, v) for i in range(episodes)]
    ids = ["%s_%02d_%03d" % (name, seed, i) for i in range(episodes)]

    t0 = time.time()
    ds = S.generate(adapter, factors, cfg=cfg, ids=ids)
    secs = time.time() - t0

    # within-step spread of the closed-loop truth, in Y units: the scale every
    # Delta on this domain will be measured against
    spreads, phi_moves, degen = [], [], 0
    n_steps = 0
    for ep in ds["episodes"]:
        moves = [st["phi_start"] for st in ep["steps"]]
        phi_moves.append(max(moves) - min(moves))
        for st in ep["steps"]:
            y = np.asarray(st["y_C"], dtype=np.float64)
            spreads.append(float(np.ptp(y)))
            degen += int(bool(st["degenerate_C"]))
            n_steps += 1

    hz = S.horizon_collapse(ds, "C")
    return {
        "variant": name, "episodes": episodes, "seconds": round(secs, 1),
        "phi_ref": float(ds["meta"]["phi_ref"]),
        "arm0_max_dev": float(ds["meta"]["arm0_max_dev"]),
        "phi_travel_median": float(np.median(phi_moves)),
        "y_spread_median": float(np.median(spreads)),
        "y_spread_p10": float(np.percentile(spreads, 10)),
        "y_spread_p90": float(np.percentile(spreads, 90)),
        "degenerate_rate": degen / float(max(n_steps, 1)),
        "plan_rho": hz["rho_mean"],
        "plan_identical": hz["identical_ranking_rate"],
        "plan_argmax": hz["argmax_agreement"],
    }


def main() -> int:
    out = []
    for name, v in VARIANTS.items():
        print("\n=== %s ===" % name, flush=True)
        try:
            row = probe(name, v)
        except Exception as exc:                             # noqa: BLE001
            print("  FAILED: %s: %s" % (type(exc).__name__, exc), flush=True)
            out.append({"variant": name, "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        for k in ("seconds", "phi_ref", "arm0_max_dev", "phi_travel_median",
                  "y_spread_median", "y_spread_p10", "y_spread_p90",
                  "degenerate_rate", "plan_rho", "plan_identical", "plan_argmax"):
            print("  %-20s %s" % (k, row[k]), flush=True)
        out.append(row)

    dst = os.path.join(os.path.dirname(CODE), "logs", "domainb_smoke.json")
    with io.open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", dst)
    return 0


if __name__ == "__main__":      # required: never execute on import
    raise SystemExit(main())
