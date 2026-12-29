"""HalfCheetah-v5 with silent actuator faults.

The state is the standard Gymnasium observation (8 positions, 9 velocities)
and the action the 6 joint torques.  A fault multiplies the gear of one
actuator, i.e. the torque that a given command produces, from a chosen step
on.  Nothing in the observation announces it.
"""

from __future__ import annotations

import numpy as np

JOINTS = ["bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
STATE = (["z", "pitch"] + [f"q_{j}" for j in JOINTS]
         + ["vx", "vz", "vpitch"] + [f"v_{j}" for j in JOINTS])
VEL = {k: 11 + k for k in range(6)}      # state index of joint k's velocity


def rollout(T: int, seed: int, fault: int | None = None, gain: float = 0.3,
            start: int = 0, action_scale: float = 0.5) -> dict:
    """One episode under smooth random torques; returns an episode dict."""
    import gymnasium as gym
    env = gym.make("HalfCheetah-v5", max_episode_steps=T + 1).unwrapped
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    gear0 = env.model.actuator_gear.copy()
    z, a = [obs], []
    u = np.zeros(6)
    for t in range(T):
        if fault is not None and t == start:
            env.model.actuator_gear[fault, 0] = gain * gear0[fault, 0]
        u = 0.7 * u + action_scale * rng.standard_normal(6)
        act = np.clip(u, -1, 1).astype(np.float32)
        obs = env.step(act)[0]
        z.append(obs)
        a.append(act)
    env.close()
    d = len(STATE)
    return {"z": np.array(z, float), "a": np.array(a, float),
            "do_mask": np.zeros((T, d)), "regime": 0,
            "shifted": [] if fault is None else [VEL[fault]],
            "start": start}
