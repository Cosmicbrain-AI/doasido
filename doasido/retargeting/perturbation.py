"""Warmup steps and random force perturbation (paper Section 3.2).

Two of the three innovations that let dynamics-aware retargeting survive noisy
reconstructed references. Both are sim-agnostic helpers driven by the sim adapter.

Warmup steps
  The first H reference frames are dangerous: a noisy first frame can be an
  unrecoverable initial state, and the annealed sampler under-explores steps that
  only appear at the very start of the horizon. We prepend H warmup steps in which
  the object is welded in place (held mid-air) while the hand is free to move; then
  the weld is released and normal simulation proceeds. No grasp heuristics: the
  existing optimizer simply gets a chance to reach a sensible grasp first. This is
  the single largest contributor to the success-rate gain in Table 3.

Random force perturbation
  The rollout horizon can trap the optimizer in local minima that track briefly
  then fail (object balanced on fingertips). Borrowing from sim-to-real, we apply
  random forces/torques to sampled rollouts so the optimizer prefers controls that
  are robust to small disturbances. Unlike contact guidance this needs no
  high-fidelity reference. Table 4 values are reproduced below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WarmupConfig:
    num_warmup_steps: int = None      # H; defaults to the planning horizon length if None
    weld_object: bool = True          # hold object fixed during warmup
    free_hand: bool = True            # let the hand move during warmup


def build_warmup_reference(reference: np.ndarray, cfg: WarmupConfig) -> tuple[np.ndarray, int]:
    """Prepend H copies of the first reference frame as warmup.

    reference: (T, ref_dim) reference trajectory.
    Returns (augmented_reference, num_warmup) where the first num_warmup steps are
    the held initial state.
    """
    H = cfg.num_warmup_steps if cfg.num_warmup_steps is not None else 0
    if H <= 0:
        return reference, 0
    warm = np.repeat(reference[:1], H, axis=0)
    return np.concatenate([warm, reference], axis=0), H


@dataclass
class PerturbationConfig:
    num_perturb_samples: int = 4      # Table 4
    perturb_force_scale: float = 0.5
    perturb_torque_scale: float = 0.5
    perturb_prob: float = 0.05        # chance of starting a perturbation at a step
    perturb_continue_prob: float = 0.95  # chance of continuing it once active


class PerturbationSampler:
    """Stateful random force/torque generator for a single rollout."""

    def __init__(self, cfg: PerturbationConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self._active = False
        self._force = np.zeros(3)
        self._torque = np.zeros(3)

    def step(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (force (3,), torque (3,)) to apply to the object this step."""
        if self._active:
            if self.rng.random() > self.cfg.perturb_continue_prob:
                self._active = False
                self._force = np.zeros(3)
                self._torque = np.zeros(3)
        elif self.rng.random() < self.cfg.perturb_prob:
            self._active = True
            self._force = self.cfg.perturb_force_scale * self.rng.standard_normal(3)
            self._torque = self.cfg.perturb_torque_scale * self.rng.standard_normal(3)
        return self._force.copy(), self._torque.copy()
