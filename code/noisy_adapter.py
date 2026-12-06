"""Actuation noise on top of the shipped scene, as a subclass -- nothing else moves.

Why a subclass and not a flag inside `mujoco_adapter.py`: every result in the paper
was produced by that file, and its `fingerprint()` is the provenance of all of them.
A subclass leaves those bytes alone and adds a fingerprint field of its own.

What the noise is
-----------------
The commanded setpoint advances by `action_scale * a`; this adds
`noise_sigma * eps` to that increment, so `noise_sigma` is a distance in metres and
can be read against one control step (0.008 m at |a| = 1). It is *not* observation
noise: the decision-time observation is untouched, and the noise enters through the
plant, which is where a pushing robot's error actually lives.

Determinism
-----------
`eps` is drawn from a generator keyed on `(noise_seed, tick)`, and `tick` travels in
`save_state`/`load_state`. Two consequences, both wanted:
  * replaying the same state reproduces the same noise, so the sampler's
    determinism check still has something to check;
  * two arms rolled from the same decision point see the SAME `eps` at the same
    tick, i.e. common random numbers. Without that, arm-to-arm differences would
    carry a noise difference and the counterfactual spread would be inflated by
    the variance of the noise rather than by the effect of the arm.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import mujoco
except ModuleNotFoundError as exc:                      # pragma: no cover
    raise ModuleNotFoundError("noisy_adapter.py requires mujoco") from exc

import mujoco_adapter as MU


class NoisyPush3D(MU.MuJoCoPush3D):
    """`MuJoCoPush3D` with `noise_sigma` metres of error per control step."""

    name = "mujoco:push3d+actuation_noise"

    def __init__(self, *, noise_sigma: float = 0.0, noise_seed: int = 0,
                 **kw) -> None:
        self.noise_sigma = float(noise_sigma)
        self.noise_seed = int(noise_seed)
        self._tick = 0
        super().__init__(**kw)

    # -- state -------------------------------------------------------------- #
    def reset(self, seed: int) -> None:
        self._tick = 0
        super().reset(seed)

    def save_state(self):
        buf, ctrl = super().save_state()
        return (buf, ctrl, int(self._tick))

    def load_state(self, state) -> None:
        buf, ctrl, tick = state
        super().load_state((buf, ctrl))
        self._tick = int(tick)

    # -- dynamics ----------------------------------------------------------- #
    def step(self, action: np.ndarray) -> None:
        if self.noise_sigma <= 0.0:
            super().step(action)
            self._tick += 1
            return
        a = np.asarray(action, dtype=np.float64).ravel()
        if a.size != 3:
            raise ValueError("expected a 3-vector action, got %r" % (a.shape,))
        eps = np.random.default_rng((self.noise_seed, self._tick)).normal(size=3)
        nxt = self._ctrl + self.action_scale * a + self.noise_sigma * eps
        nxt = np.clip(nxt, self._ctrl_lo, self._ctrl_hi)
        self._ctrl = nxt
        self.data.ctrl[:] = nxt
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self._tick += 1

    # -- provenance ---------------------------------------------------------- #
    def set_factors(self, **kw) -> None:
        # the base implementation rebuilds the model through __init__, which would
        # reset the noise parameters to their defaults: keep them across the call.
        sig, sd = self.noise_sigma, self.noise_seed
        super().set_factors(**kw)
        self.noise_sigma, self.noise_seed = sig, sd

    def fingerprint(self):
        f = super().fingerprint()
        f["scene"] = "push3d + actuation noise"
        f["noise_sigma_per_control_step"] = self.noise_sigma
        f["noise_seed"] = self.noise_seed
        return f
