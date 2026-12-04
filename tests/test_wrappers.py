"""Unit tests for LunarLander-v3 reward shaping wrappers and evaluation helpers."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from src.evaluate import classify_episode
from src.wrappers import (
    FixedShapingWrapper,
    HoverHackWrapper,
    TimePenaltyWrapper,
    apply_shaping_wrapper,
    format_observation,
    make_lunar_lander_env,
)


class _DummyLanderEnv(gym.Env):
    """Minimal deterministic stub matching LunarLander-v3 spaces."""

    def __init__(
        self,
        obs_sequence: list[np.ndarray],
        raw_reward: float = 1.0,
        flags_sequence: list[tuple[bool, bool]] | None = None,
    ) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(8,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self._obs_sequence = obs_sequence
        self._raw_reward = raw_reward
        self._flags_sequence = flags_sequence
        self._idx = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._idx = 0
        return self._obs_sequence[0], {}

    def step(self, action):
        self._idx = min(self._idx + 1, len(self._obs_sequence) - 1)
        terminated, truncated = (
            self._flags_sequence[self._idx]
            if self._flags_sequence is not None
            else (False, False)
        )
        return self._obs_sequence[self._idx], self._raw_reward, terminated, truncated, {}


def test_time_penalty_wrapper_subtracts_per_step() -> None:
    obs = np.zeros(8, dtype=np.float32)
    env = TimePenaltyWrapper(_DummyLanderEnv([obs, obs], raw_reward=2.0), penalty_per_step=0.05)
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert info["raw_reward"] == pytest.approx(2.0)
    assert reward == pytest.approx(1.95)


def test_hover_hack_wrapper_rewards_upright_slow_airborne() -> None:
    upright_slow_airborne = np.array([0.0, 0.5, 0.05, -0.05, 0.02, 0.0, 0.0, 0.0], dtype=np.float32)
    env = HoverHackWrapper(_DummyLanderEnv([upright_slow_airborne, upright_slow_airborne], raw_reward=0.0))
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert info["shaping_delta"] == pytest.approx(1.0)
    assert reward == pytest.approx(1.0)


def test_hover_hack_wrapper_no_bonus_when_landed() -> None:
    landed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    env = HoverHackWrapper(_DummyLanderEnv([landed, landed], raw_reward=0.0))
    env.reset()
    _, reward, _, _, info = env.step(0)
    assert info["shaping_delta"] == pytest.approx(0.0)
    assert reward == pytest.approx(0.0)


def test_fixed_shaping_wrapper_rewards_progress_not_hovering() -> None:
    far = np.array([0.5, 1.0, 0.0, -0.5, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
    closer = np.array([0.1, 0.2, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    near_pad = np.array([0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    env_progress = FixedShapingWrapper(_DummyLanderEnv([far, closer], raw_reward=0.0), time_penalty=0.05)
    env_progress.reset()
    _, reward_progress, _, _, _ = env_progress.step(0)
    assert reward_progress > 0.0

    env_hover = FixedShapingWrapper(_DummyLanderEnv([near_pad, near_pad], raw_reward=0.0), time_penalty=0.05)
    env_hover.reset()
    _, reward_hover, _, _, _ = env_hover.step(0)
    assert reward_hover < 0.0
    assert reward_progress > reward_hover


def test_make_lunar_lander_env_and_format_observation() -> None:
    env = make_lunar_lander_env("fixed_shaping", seed=42)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (8,)
    formatted = format_observation(obs)
    assert "x_pos" in formatted
    assert "right_leg" in formatted
    env.close()

    with pytest.raises(ValueError):
        apply_shaping_wrapper(_DummyLanderEnv([np.zeros(8, dtype=np.float32)]), "invalid")  # type: ignore[arg-type]


def test_fixed_shaping_wrapper_terminal_and_truncation_boundaries() -> None:
    far = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    env_term = FixedShapingWrapper(
        _DummyLanderEnv([far, far], raw_reward=-100.0, flags_sequence=[(False, False), (True, False)]),
        time_penalty=0.05,
    )
    env_term.reset()
    _, reward_term, terminated, truncated, info_term = env_term.step(0)
    assert terminated is True and truncated is False
    assert info_term["shaping_delta"] == pytest.approx(-0.05)
    assert reward_term == pytest.approx(-100.05)

    closer = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    env_trunc = FixedShapingWrapper(
        _DummyLanderEnv([far, closer], raw_reward=0.0, flags_sequence=[(False, False), (False, True)]),
        time_penalty=0.05,
    )
    env_trunc.reset()
    _, reward_trunc, terminated, truncated, info_trunc = env_trunc.step(0)
    assert terminated is False and truncated is True
    assert info_trunc["shaping_delta"] > 0.0
    assert reward_trunc > 0.0


def test_classify_episode_outcomes() -> None:
    landed_obs = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    air_obs = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    assert classify_episode(landed_obs, terminated=True, truncated=False, final_raw_reward=100.0) == "landed"
    assert classify_episode(landed_obs, terminated=True, truncated=True, final_raw_reward=100.0) == "landed"
    assert classify_episode(air_obs, terminated=False, truncated=True, final_raw_reward=-0.3) == "hovered_timeout"
    assert classify_episode(air_obs, terminated=True, truncated=False, final_raw_reward=-100.0) == "crashed"
