"""Step 2: Watch a random rocket crash and inspect the 8 observation numbers."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from gymnasium.wrappers import RecordVideo

from src.wrappers import ACTION_NAMES, format_observation, make_lunar_lander_env


def run_random_demo(
    episodes: int = 3,
    seed: int = 42,
    record_dir: Path | None = None,
    gif_path: Path | None = None,
    print_frames: int = 3,
) -> list[float]:
    """Run random actions in LunarLander-v3, printing observations and optionally recording."""
    render_mode = "rgb_array" if (record_dir or gif_path) else None
    env = make_lunar_lander_env(shaping_mode="none", render_mode=render_mode)

    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        env = RecordVideo(
            env,
            video_folder=str(record_dir),
            name_prefix="random_crash",
            episode_trigger=lambda ep: ep == 0,
            disable_logger=True,
        )

    scores: list[float] = []
    gif_frames: list[np.ndarray] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        step_idx = 0

        print(f"\n=== Random Episode {ep + 1}/{episodes} ===")
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated

            if ep == 0 and step_idx < print_frames:
                print(f"\nFrame {step_idx + 1} | Action: {ACTION_NAMES[int(action)]} | Reward: {reward:+.3f}")
                print(format_observation(obs))

            if ep == 0 and gif_path is not None:
                frame = env.render()
                if frame is not None:
                    gif_frames.append(frame)

            step_idx += 1

        scores.append(total_reward)
        print(f"Episode {ep + 1} finished in {step_idx} frames | Total score: {total_reward:.2f}")

    env.close()

    if gif_path is not None and gif_frames:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(gif_path, gif_frames[::2], fps=25, loop=0)
        print(f"Saved random crash GIF to {gif_path}")

    print(f"\nRandom policy mean score over {episodes} episodes: {np.mean(scores):.2f}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a random policy on LunarLander-v3.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--record-dir", type=Path, default=None, help="Directory to save MP4 recording.")
    parser.add_argument("--gif-path", type=Path, default=None, help="Path to save animated GIF.")
    args = parser.parse_args()

    run_random_demo(
        episodes=args.episodes,
        seed=args.seed,
        record_dir=args.record_dir,
        gif_path=args.gif_path,
    )


if __name__ == "__main__":
    main()
