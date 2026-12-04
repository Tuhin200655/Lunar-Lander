"""Run the full Lunar Lander RL & Reward Shaping experiment suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import evaluate_model, record_clip
from src.random_agent import run_random_demo
from src.train import train_ppo
from src.wrappers import ShapingMode

EXPERIMENTS: list[tuple[str, ShapingMode, str]] = [
    ("ppo_baseline", "none", "PPO Baseline (built-in reward)"),
    ("time_penalty", "time_penalty", "Time Penalty (-0.05/frame)"),
    ("hover_hack", "hover_hack", "Reward Hack (+1/frame upright & slow)"),
    ("fixed_shaping", "fixed_shaping", "Fixed Shaping (potential delta - 0.05/frame)"),
]


def plot_results(
    histories: dict[str, list[dict[str, float]]],
    eval_summaries: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Create a 2-panel comparison figure: learning curves + final unwrapped eval."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    colors = {
        "ppo_baseline": "#2563eb",
        "time_penalty": "#0d9488",
        "hover_hack": "#dc2626",
        "fixed_shaping": "#16a34a",
    }

    ax_curve = axes[0]
    for exp_name, _, label in EXPERIMENTS:
        hist = histories.get(exp_name, [])
        if not hist:
            continue
        steps = [h["timesteps"] / 1000.0 for h in hist]
        unwrapped = [h["unwrapped_mean"] for h in hist]
        ax_curve.plot(steps, unwrapped, label=label, color=colors[exp_name], linewidth=2.2)

    ax_curve.axhline(200.0, color="#6b7280", linestyle="--", linewidth=1.2, label="Solved threshold (200)")
    ax_curve.set_title("Learning Curves (Evaluated on Unwrapped LunarLander-v3)")
    ax_curve.set_xlabel("Training Timesteps (thousands)")
    ax_curve.set_ylabel("Mean Unwrapped Episode Reward")
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(fontsize=8.5, loc="lower right")

    ax_bar = axes[1]
    short_labels = {
        "ppo_baseline": "Baseline",
        "time_penalty": "Time\nPenalty",
        "hover_hack": "Hover\nHack",
        "fixed_shaping": "Fixed\nShaping",
    }
    available = [exp_name for exp_name, _, _ in EXPERIMENTS if exp_name in eval_summaries]
    means = [eval_summaries[n]["unwrapped_mean"] for n in available]
    stds = [eval_summaries[n]["unwrapped_std"] for n in available]
    bar_colors = [colors[n] for n in available]

    x = np.arange(len(available))
    bars = ax_bar.bar(x, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.88)
    ax_bar.axhline(200.0, color="#6b7280", linestyle="--", linewidth=1.2)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([short_labels[n] for n in available], fontsize=9.5)
    ep_counts = {eval_summaries[n].get("episodes") for n in available}
    ep_suffix = f" ({next(iter(ep_counts))} Episodes)" if len(ep_counts) == 1 else ""
    ax_bar.set_title(f"Final Unwrapped Evaluation{ep_suffix}")
    ax_bar.set_ylabel("Mean Unwrapped Reward (+/- std)")
    ax_bar.grid(axis="y", alpha=0.25)

    for bar, mean, name in zip(bars, means, available):
        ep_len = eval_summaries[name]["mean_ep_len"]
        y_pos = max(mean, 0) + 18
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{mean:.1f}\n({ep_len:.0f}f)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved comparison plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Lunar Lander RL & Reward Shaping suite.")
    parser.add_argument("--timesteps", type=int, default=800_000, help="Timesteps per experiment.")
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel training envs.")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Unwrapped evaluation episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of experiments to retrain (e.g. ppo_baseline time_penalty fixed_shaping).",
    )
    args = parser.parse_args()

    videos_dir = args.output_root / "videos"
    gifs_dir = args.output_root / "gifs"
    summary_path = args.output_root / "results_summary.json"
    existing_summary: dict[str, Any] = {}
    if summary_path.exists():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if args.only is None or "random" in args.only:
        print("=== Step 1/3: Random Baseline Demo ===")
        random_scores = run_random_demo(
            episodes=5,
            seed=args.seed,
            record_dir=videos_dir,
            gif_path=gifs_dir / "random_crash.gif",
        )
    else:
        random_scores = existing_summary.get("random_baseline_scores", [])

    histories: dict[str, list[dict[str, float]]] = {}
    eval_summaries: dict[str, dict[str, Any]] = dict(existing_summary.get("experiments", {}))

    print("\n=== Step 2/3: Training & Evaluating PPO Experiments ===")
    for exp_name, shaping_mode, description in EXPERIMENTS:
        if args.only is not None and exp_name not in args.only:
            hist_file = args.output_root / "metrics" / f"{exp_name}_history.json"
            if hist_file.exists():
                histories[exp_name] = json.loads(hist_file.read_text(encoding="utf-8")).get("history", [])
            continue

        print(f"\n--- Experiment: {description} ---")
        model_path, history = train_ppo(
            shaping_mode=shaping_mode,
            exp_name=exp_name,
            timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed,
            eval_freq=max(50_000, args.timesteps // 16),
            output_root=args.output_root,
        )
        histories[exp_name] = history

        summary = evaluate_model(
            model_path=model_path,
            episodes=args.eval_episodes,
            seed=args.seed + 5000,
            shaping_mode=shaping_mode,
        )
        summary["description"] = description
        summary["shaping_mode"] = shaping_mode
        eval_summaries[exp_name] = summary

        print(
            f"  Unwrapped eval ({args.eval_episodes} eps): "
            f"{summary['unwrapped_mean']:.2f} +/- {summary['unwrapped_std']:.2f} | "
            f"shaped={summary['shaped_mean']:.2f} | "
            f"len={summary['mean_ep_len']:.1f} | "
            f"outcomes={summary['outcomes']}"
        )

        record_clip(
            model_path=model_path,
            clip_name=exp_name,
            video_dir=videos_dir,
            gif_path=gifs_dir / f"{exp_name}.gif",
            seed=args.seed + 5000,
            episodes=1,
        )

    print("\n=== Step 3/3: Saving Summary & Plots ===")
    summary_payload = {
        "random_baseline_mean": float(np.mean(random_scores)),
        "random_baseline_scores": random_scores,
        "experiments": eval_summaries,
    }
    summary_path = args.output_root / "results_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved summary JSON to {summary_path}")

    plot_results(histories, eval_summaries, args.output_root / "comparison_plot.png")


if __name__ == "__main__":
    main()
