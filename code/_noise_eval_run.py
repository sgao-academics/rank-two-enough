"""Wait for each noise level to finish generating, then evaluate it.

Runs the SAME `_domainb_eval.py` used for the second domain, with `--data-dir` pointed
at the level, so the three quantities are computed by one implementation. The rank
grid stops at four (the turn is at two) and the diagnostics cover all three horizons,
which is the split of work the noise figure needs.

Levels are picked up as they complete, so this can be started while the generator is
still on the later levels.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable          # whatever interpreter is running this file also runs the eval
EVAL = os.path.join(HERE, "_domainb_eval.py")
LOGS = os.path.join(ROOT, "logs")

LEVELS = ["s05", "s10", "s25"]
NEED = 36          # 3 configs x 12 seeds


def count(level: str) -> int:
    d = os.path.join(ROOT, "data", "noise_%s" % level)
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.endswith(".json")])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for level in LEVELS:
        out = os.path.join(LOGS, "noise_%s_eval.json" % level)
        if os.path.exists(out):
            print("%s already evaluated" % level, flush=True)
            continue
        t0 = time.time()
        while count(level) < NEED:
            if time.time() - t0 > 90 * 60:
                print("%s: gave up waiting" % level, flush=True)
                break
            time.sleep(60)
        if count(level) < NEED:
            continue
        cmd = [PY, "-X", "utf8", EVAL,
               "--data-dir", os.path.join(ROOT, "data", "noise_%s" % level),
               "--tag", "N_%s" % level,
               "--configs", "m3", "--ranks", "1", "2", "3", "4",
               "--diag-configs", "m3", "H4", "H8",
               "--out", "noise_%s_eval.json" % level]
        print("%s: evaluating (36 datasets)" % level, flush=True)
        with io.open(os.path.join(LOGS, "noise_%s_eval.log" % level), "w",
                     encoding="utf-8") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.join(ROOT, "code"))
        print("%s: done in %.0f min" % (level, (time.time() - t0) / 60.0), flush=True)
    print("all levels done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
