"""Step 4 & Verification: Evaluate a trained PPO model on unwrapped LunarLander-v3 and record clips."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

from src.wrappers import ShapingMode, apply_shaping_wrapper


def classify_episode(
    final_obs: np.ndarray,
    terminated: bool,
    truncated: bool,
    final_raw_reward: float,
) -> str:
    """Classify an episode outcome as 'landed', 'hovered_timeout', or 'crashed'."""
    if terminated:
        _, _, _, _, _, _, left_leg, right_leg = final_obs
        if final_raw_reward >= 100.0 or (final_raw_reward > 0.0 and (left_leg > 0.5 or right_leg > 0.5)):
            return "landed"
        return "crashed"
    if truncated:
        return "hovered_timeout"
    return "crashed"


def evaluate_model(
    model_path: Path,
    episodes: int = 20,
    seed: int = 2026,
    shaping_mode: ShapingMode = "none",
) -> dict[str, Any]:
    """Evaluate a saved PPO model on unwrapped LunarLander-v3 (and optionally shaped)."""
    model = PPO.load(model_path)
    env = gym.make("LunarLander-v3")
    if shaping_mode != "none":
        env = apply_shaping_wrapper(env, shaping_mode)

    raw_rewards: list[float] = []
    shaped_rewards: list[float] = []
    lengths: list[int] = []
    outcomes: dict[str, int] = {"landed": 0, "hovered_timeout": 0, "crashed": 0}

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_raw = 0.0
        ep_shaped = 0.0
        last_raw = 0.0
        steps = 0
        terminated = False
        truncated = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            last_raw = float(info.get("raw_reward", reward))
            ep_shaped += float(reward)
            ep_raw += last_raw
            steps += 1
            done = terminated or truncated

        raw_rewards.append(ep_raw)
        shaped_rewards.append(ep_shaped)
        lengths.append(steps)
        outcome = classify_episode(obs, terminated, truncated, last_raw)
        outcomes[outcome] += 1

    env.close()

    solved_count = sum(1 for r in raw_rewards if r >= 200.0)
    summary = {
        "model_path": str(model_path),
        "episodes": episodes,
        "unwrapped_mean": float(np.mean(raw_rewards)),
        "unwrapped_std": float(np.std(raw_rewards)),
        "unwrapped_min": float(np.min(raw_rewards)),
        "unwrapped_max": float(np.max(raw_rewards)),
        "shaped_mean": float(np.mean(shaped_rewards)),
        "mean_ep_len": float(np.mean(lengths)),
        "solved_rate_200": float(solved_count / episodes),
        "outcomes": outcomes,
    }
    return summary


def record_clip(
    model_path: Path,
    clip_name: str,
    video_dir: Path,
    gif_path: Path | None = None,
    seed: int = 2026,
    episodes: int = 1,
) -> Path | None:
    """Record MP4 (via Gymnasium RecordVideo) and optional GIF on unwrapped LunarLander-v3."""
    model = PPO.load(model_path)
    video_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        name_prefix=clip_name,
        episode_trigger=lambda ep: ep < episodes,
        disable_logger=True,
    )

    gif_frames: list[np.ndarray] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        steps = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            ep_reward += float(reward)
            steps += 1
            done = terminated or truncated
            if ep == 0 and gif_path is not None:
                frame = env.render()
                if frame is not None:
                    gif_frames.append(frame)
        print(f"  Recorded {clip_name} ep {ep + 1}: score={ep_reward:.2f}, frames={steps}")

    env.close()

    if gif_path is not None and gif_frames:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(gif_path, gif_frames[::2], fps=25, loop=0)
        print(f"  Saved GIF to {gif_path}")

    mp4_files = sorted(video_dir.glob(f"{clip_name}*.mp4"))
    return mp4_files[0] if mp4_files else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO LunarLander-v3 model.")
    parser.add_argument("model_path", type=Path, help="Path to saved PPO .zip model.")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes (>=10 recommended).")
    parser.add_argument("--seed", type=int, default=2026, help="Base evaluation seed.")
    parser.add_argument(
        "--shaping",
        type=str,
        default="none",
        choices=["none", "time_penalty", "hover_hack", "fixed_shaping"],
        help="Optional wrapper for comparing shaped vs unwrapped score (unwrapped is always reported).",
    )
    parser.add_argument("--record-dir", type=Path, default=None, help="Directory to save MP4 video.")
    parser.add_argument("--clip-name", type=str, default="lander_eval", help="Prefix for recorded clip.")
    parser.add_argument("--gif-path", type=Path, default=None, help="Optional path to save GIF.")
    args = parser.parse_args()

    summary = evaluate_model(
        model_path=args.model_path,
        episodes=args.episodes,
        seed=args.seed,
        shaping_mode=args.shaping,
    )
    print("\n=== Unwrapped Evaluation Summary ===")
    print(f"Model:           {summary['model_path']}")
    print(f"Episodes:        {summary['episodes']}")
    print(f"Unwrapped score: {summary['unwrapped_mean']:.2f} +/- {summary['unwrapped_std']:.2f} "
          f"(min={summary['unwrapped_min']:.2f}, max={summary['unwrapped_max']:.2f})")
    if args.shaping != "none":
        print(f"Shaped score:    {summary['shaped_mean']:.2f}")
    print(f"Mean length:     {summary['mean_ep_len']:.1f} frames")
    print(f"Solved (>=200):  {summary['solved_rate_200'] * 100:.1f}%")
    print(f"Outcomes:        {summary['outcomes']}")

    if args.record_dir is not None or args.gif_path is not None:
        vid_dir = args.record_dir or Path("outputs/videos")
        record_clip(
            model_path=args.model_path,
            clip_name=args.clip_name,
            video_dir=vid_dir,
            gif_path=args.gif_path,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
