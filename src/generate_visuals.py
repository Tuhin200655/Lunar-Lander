"""Generate annotated JPG figures from recorded episodes and experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np


def _read_sampled_frames(gif_path: Path, fractions: list[float]) -> list[np.ndarray]:
    """Read specific fractional frames from a GIF without loading the whole file into RAM."""
    with imageio.get_reader(gif_path) as reader:
        n = reader.get_length()
        indices = [min(int(f * (n - 1)), n - 1) for f in fractions]
        return [reader.get_data(idx) for idx in indices]


def make_environment_overview_jpg(gifs_dir: Path, out_path: Path) -> None:
    """Create an annotated LunarLander-v3 frame showing the 8 observations and 4 actions."""
    mid_frame = _read_sampled_frames(gifs_dir / "ppo_baseline.gif", [0.33])[0]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    ax.imshow(mid_frame)
    ax.axis("off")
    ax.set_title("LunarLander-v3 State & Action Space Overview", fontsize=14, fontweight="bold", pad=12)

    obs_text = (
        "8-Float Observation Vector (50 FPS)\n"
        "1. x_pos       : left / right of pad\n"
        "2. y_pos       : height above pad\n"
        "3. vx          : horizontal speed\n"
        "4. vy          : vertical speed\n"
        "5. angle       : tilt (radians)\n"
        "6. angular_vel : spin rate\n"
        "7. left_leg    : ground contact (0/1)\n"
        "8. right_leg   : ground contact (0/1)"
    )
    act_text = (
        "4 Discrete Actions\n"
        "0 : Do nothing       (0 fuel)\n"
        "1 : Left engine      (-0.03)\n"
        "2 : Main engine      (-0.30)\n"
        "3 : Right engine     (-0.03)\n\n"
        "Terminal Reward:\n"
        "+100 safe landing | -100 crash\n"
        "Solved threshold: >= 200 avg"
    )

    box_style = dict(boxstyle="round,pad=0.5", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.88)
    ax.text(
        0.02, 0.96, obs_text,
        transform=ax.transAxes, va="top", ha="left",
        fontsize=8.5, family="monospace", color="#f8fafc", bbox=box_style,
    )
    ax.text(
        0.98, 0.96, act_text,
        transform=ax.transAxes, va="top", ha="right",
        fontsize=8.5, family="monospace", color="#f8fafc", bbox=box_style,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="jpeg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)


def make_behavior_storyboard_jpg(gifs_dir: Path, summary_path: Path, out_path: Path) -> None:
    """Create a 4x4 storyboard comparing Random, Baseline, Hover Hack, and Fixed Shaping."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rand_mean = summary.get("random_baseline_mean", 0.0)
    exps = summary.get("experiments", {})

    def _fmt(key: str, title: str) -> str:
        e = exps.get(key, {})
        u = e.get("unwrapped_mean", 0.0)
        s = e.get("shaped_mean", u)
        landed = e.get("outcomes", {}).get("landed", 0)
        eps = e.get("episodes", 0)
        if key == "hover_hack":
            return f"{title}\n({u:+.1f} raw / {s:+.1f} shaped)"
        return f"{title}\n({u:+.1f}, {landed}/{eps} landed)"

    runs = [
        ("random_crash.gif", f"Random Policy\n({rand_mean:+.1f}, crashes)"),
        ("ppo_baseline.gif", _fmt("ppo_baseline", "PPO Baseline")),
        ("hover_hack.gif", _fmt("hover_hack", "Hover Reward Hack")),
        ("fixed_shaping.gif", _fmt("fixed_shaping", "Fixed Shaping")),
    ]
    stage_labels = ["Start (0%)", "Early (33%)", "Late (66%)", "End (100%)"]

    fig, axes = plt.subplots(4, 4, figsize=(13, 10), dpi=140)
    for row_idx, (gif_name, row_title) in enumerate(runs):
        sampled = _read_sampled_frames(gifs_dir / gif_name, [0.0, 0.33, 0.66, 1.0])
        for col_idx, frame in enumerate(sampled):
            ax = axes[row_idx, col_idx]
            ax.imshow(frame)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(stage_labels[col_idx], fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold", rotation=0, labelpad=85, va="center")

    fig.suptitle("Episode Trajectory Comparison Across Policies", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="jpeg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)


def make_shaping_comparison_jpg(summary_path: Path, out_path: Path) -> None:
    """Create a 2-panel JPG showing Shaped vs Unwrapped Score and Mean Episode Length."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))["experiments"]
    keys = ["ppo_baseline", "time_penalty", "hover_hack", "fixed_shaping"]
    labels = ["PPO\nBaseline", "Time\nPenalty", "Hover\nHack", "Fixed\nShaping"]

    unwrapped = [data[k]["unwrapped_mean"] for k in keys]
    shaped = [data[k]["shaped_mean"] for k in keys]
    lengths = [data[k]["mean_ep_len"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    x = np.arange(len(keys))
    w = 0.36

    b1 = ax1.bar(x - w / 2, unwrapped, width=w, label="Unwrapped Score (True Task)", color="#2563eb")
    b2 = ax1.bar(x + w / 2, shaped, width=w, label="Shaped Score (Training Signal)", color="#f59e0b")
    ax1.axhline(200.0, color="#6b7280", linestyle="--", linewidth=1.2, label="Solved Threshold (200)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Episode Score")
    ax1.set_title("Shaped vs. Unwrapped Score (Reward Hacking Gap)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + (18 if h >= 0 else -38),
            f"{h:.0f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    bar_colors = ["#2563eb", "#0d9488", "#dc2626", "#16a34a"]
    b3 = ax2.bar(x, lengths, color=bar_colors, alpha=0.88)
    ax2.axhline(1000.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Max Horizon (1000 frames)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Mean Episode Length (frames)")
    ax2.set_title("Episode Duration (Hover Hack Hits 1,000-Frame Timeout)")
    ax2.set_ylim(0, 1150)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    for bar in b3:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 18,
            f"{h:.0f}f",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="jpeg", bbox_inches="tight", pil_kwargs={"quality": 92})
    plt.close(fig)


def main() -> None:
    gifs_dir = Path("outputs/gifs")
    images_dir = Path("outputs/images")
    summary_path = Path("outputs/results_summary.json")
    make_environment_overview_jpg(gifs_dir, images_dir / "environment_overview.jpg")
    make_behavior_storyboard_jpg(gifs_dir, summary_path, images_dir / "behavior_storyboard.jpg")
    make_shaping_comparison_jpg(summary_path, images_dir / "shaping_comparison.jpg")
    print("Generated JPGs in outputs/images/")


if __name__ == "__main__":
    main()
