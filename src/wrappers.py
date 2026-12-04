"""Custom Gymnasium wrappers for LunarLander-v3 reward shaping experiments."""

from __future__ import annotations

import math
from typing import Any, Literal

import gymnasium as gym
import numpy as np

ShapingMode = Literal["none", "time_penalty", "hover_hack", "fixed_shaping"]

OBSERVATION_SPEC: list[tuple[str, str]] = [
    ("x_pos", "left / right of the pad"),
    ("y_pos", "height above the pad"),
    ("vx", "sideways speed"),
    ("vy", "up / down speed"),
    ("angle", "tilt (in radians)"),
    ("angular_vel", "how fast it is spinning"),
    ("left_leg", "left leg on the ground (0 or 1)"),
    ("right_leg", "right leg on the ground (0 or 1)"),
]

ACTION_NAMES: dict[int, str] = {
    0: "Do nothing",
    1: "Fire left engine",
    2: "Fire main engine",
    3: "Fire right engine",
}


def format_observation(obs: np.ndarray) -> str:
    """Return a human-readable multi-line string for the 8-element observation."""
    lines = []
    for idx, ((name, desc), val) in enumerate(zip(OBSERVATION_SPEC, obs), start=1):
        lines.append(f"  {idx}. {name:<12s} = {val: .4f}  ({desc})")
    return "\n".join(lines)


class TimePenaltyWrapper(gym.Wrapper):
    """Adds a small per-frame charge so taking too long is slightly penalized."""

    def __init__(self, env: gym.Env, penalty_per_step: float = 0.05) -> None:
        super().__init__(env)
        self.penalty_per_step = penalty_per_step

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = float(reward)
        shaped_reward = float(reward) - self.penalty_per_step
        info["shaping_delta"] = -self.penalty_per_step
        return obs, shaped_reward, terminated, truncated, info


class HoverHackWrapper(gym.Wrapper):
    """Intentional reward-hacking wrapper: +1 per frame while upright & slow in mid-air.

    Because episodes are capped at 1,000 frames, hovering collects up to ~1,000
    bonus points while landing ends the episode and stops the payments.
    """

    def __init__(
        self,
        env: gym.Env,
        hover_bonus: float = 1.0,
        max_angle: float = 0.25,
        max_speed: float = 0.25,
        min_height: float = 0.05,
    ) -> None:
        super().__init__(env)
        self.hover_bonus = hover_bonus
        self.max_angle = max_angle
        self.max_speed = max_speed
        self.min_height = min_height

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = float(reward)

        _, y_pos, vx, vy, angle, _, left_leg, right_leg = obs
        is_upright = abs(float(angle)) < self.max_angle
        is_slow = abs(float(vx)) < self.max_speed and abs(float(vy)) < self.max_speed
        is_airborne = float(y_pos) > self.min_height and left_leg == 0 and right_leg == 0

        bonus = self.hover_bonus if (is_upright and is_slow and is_airborne) else 0.0
        info["shaping_delta"] = bonus
        return obs, float(reward) + bonus, terminated, truncated, info


class FixedShapingWrapper(gym.Wrapper):
    """Fixes reward hacking using potential-based progress shaping + a small time fee.

    Instead of paying for sitting in a good state, this rewards *improvement*
    between frames: `gamma * phi(s') - phi(s)`, plus a small per-step time fee
    so hovering/waiting costs points rather than earning them.
    """

    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        time_penalty: float = 0.05,
        potential_scale: float = 10.0,
    ) -> None:
        super().__init__(env)
        self.gamma = gamma
        self.time_penalty = time_penalty
        self.potential_scale = potential_scale
        self._prev_potential: float | None = None

    def _potential(self, obs: np.ndarray) -> float:
        x_pos, y_pos, vx, vy, angle, angular_vel, left_leg, right_leg = obs
        dist = math.hypot(float(x_pos), float(y_pos))
        speed = math.hypot(float(vx), float(vy))
        tilt = abs(float(angle)) + 0.2 * abs(float(angular_vel))
        legs = float(left_leg) + float(right_leg)
        return self.potential_scale * (-dist - 0.5 * speed - 0.5 * tilt + 0.25 * legs)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_potential = self._potential(obs)
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = float(reward)

        curr_potential = self._potential(obs)
        prev_potential = self._prev_potential if self._prev_potential is not None else curr_potential
        # On true termination, drop progress shaping so terminal state potential does not leak
        # or reward crashing; keep observed potential on time-limit truncation for bootstrapping.
        progress_bonus = 0.0 if terminated else (self.gamma * curr_potential - prev_potential)
        self._prev_potential = curr_potential

        shaping_delta = progress_bonus - self.time_penalty
        info["shaping_delta"] = shaping_delta
        return obs, float(reward) + shaping_delta, terminated, truncated, info


def apply_shaping_wrapper(env: gym.Env, mode: ShapingMode) -> gym.Env:
    """Wrap an environment with the requested reward-shaping mode."""
    if mode == "none":
        return env
    if mode == "time_penalty":
        return TimePenaltyWrapper(env)
    if mode == "hover_hack":
        return HoverHackWrapper(env)
    if mode == "fixed_shaping":
        return FixedShapingWrapper(env)
    raise ValueError(f"Unknown shaping mode: {mode!r}")


def make_lunar_lander_env(
    shaping_mode: ShapingMode = "none",
    render_mode: str | None = None,
    seed: int | None = None,
) -> gym.Env:
    """Create a LunarLander-v3 environment with optional reward-shaping wrapper."""
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = apply_shaping_wrapper(env, shaping_mode)
    if seed is not None:
        env.reset(seed=seed)
    return env
