"""Step 3 & 5: Train PPO on LunarLander-v3 with optional reward shaping."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from src.wrappers import ShapingMode, apply_shaping_wrapper


class UnwrappedEvalCallback(BaseCallback):
    """Periodically evaluates the policy on both the shaped and unwrapped envs."""

    def __init__(
        self,
        shaping_mode: ShapingMode,
        eval_freq: int = 25_000,
        n_eval_episodes: int = 10,
        seed: int = 1000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.shaping_mode = shaping_mode
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.seed = seed
        self.history: list[dict[str, float]] = []
        self._last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = self.num_timesteps

        unwrapped_env = Monitor(gym.make("LunarLander-v3"))
        unwrapped_env.reset(seed=self.seed)
        raw_rewards, raw_lengths = evaluate_policy(
            self.model,
            unwrapped_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=True,
            return_episode_rewards=True,
        )
        unwrapped_env.close()

        record: dict[str, float] = {
            "timesteps": float(self.num_timesteps),
            "unwrapped_mean": float(np.mean(raw_rewards)),
            "unwrapped_std": float(np.std(raw_rewards)),
            "mean_ep_len": float(np.mean(raw_lengths)),
        }

        if self.shaping_mode != "none":
            shaped_env = Monitor(apply_shaping_wrapper(gym.make("LunarLander-v3"), self.shaping_mode))
            shaped_env.reset(seed=self.seed)
            shaped_rewards, _ = evaluate_policy(
                self.model,
                shaped_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True,
                return_episode_rewards=True,
            )
            shaped_env.close()
            record["shaped_mean"] = float(np.mean(shaped_rewards))
        else:
            record["shaped_mean"] = record["unwrapped_mean"]

        self.history.append(record)
        if self.verbose:
            print(
                f"  [Eval @ {self.num_timesteps:>7,d} steps] "
                f"unwrapped={record['unwrapped_mean']:7.2f} +/- {record['unwrapped_std']:5.2f} | "
                f"shaped={record['shaped_mean']:7.2f} | len={record['mean_ep_len']:5.1f}"
            )
        return True


def train_ppo(
    shaping_mode: ShapingMode = "none",
    exp_name: str | None = None,
    timesteps: int = 400_000,
    n_envs: int = 4,
    seed: int = 42,
    eval_freq: int = 25_000,
    output_root: Path = Path("outputs"),
) -> tuple[Path, list[dict[str, float]]]:
    """Train a PPO agent on LunarLander-v3 and save model + training history."""
    name = exp_name or shaping_mode
    model_dir = output_root / "models" / name
    metrics_dir = output_root / "metrics"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    def _make_env():
        env = gym.make("LunarLander-v3")
        return apply_shaping_wrapper(env, shaping_mode)

    vec_env = make_vec_env(_make_env, n_envs=n_envs, seed=seed)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        seed=seed,
        verbose=1,
    )

    callback = UnwrappedEvalCallback(
        shaping_mode=shaping_mode,
        eval_freq=eval_freq,
        n_eval_episodes=10,
        seed=seed + 1000,
    )

    print(f"\n=== Training PPO ({name}, shaping={shaping_mode}, timesteps={timesteps:,}) ===")
    start_time = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
    elapsed = time.perf_counter() - start_time

    model_path = model_dir / "ppo_lunarlander.zip"
    model.save(model_path)
    vec_env.close()

    history_path = metrics_dir / f"{name}_history.json"
    payload = {
        "experiment": name,
        "shaping_mode": shaping_mode,
        "timesteps": timesteps,
        "n_envs": n_envs,
        "seed": seed,
        "train_seconds": round(elapsed, 2),
        "history": callback.history,
    }
    history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved model to {model_path} ({elapsed:.1f}s)")
    print(f"Saved training history to {history_path}")
    return model_path, callback.history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3.")
    parser.add_argument(
        "--shaping",
        type=str,
        default="none",
        choices=["none", "time_penalty", "hover_hack", "fixed_shaping"],
        help="Reward shaping mode.",
    )
    parser.add_argument("--name", type=str, default=None, help="Experiment name (defaults to shaping mode).")
    parser.add_argument("--timesteps", type=int, default=400_000, help="Total training timesteps.")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel environments.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--eval-freq", type=int, default=25_000, help="Evaluation frequency in steps.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Root output directory.")
    args = parser.parse_args()

    train_ppo(
        shaping_mode=args.shaping,
        exp_name=args.name,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        eval_freq=args.eval_freq,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
