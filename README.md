# Lunar Lander RL: Training an AI to Land a Rocket with Reward Shaping

A reinforcement learning project using **Gymnasium (`LunarLander-v3`)** and **Stable-Baselines3 (PPO)** to train a rocket lander from scratch, demonstrate **reward hacking** with a naive per-frame hover bonus, and fix it using **potential-based reward shaping** plus a per-frame time fee.

For full A-to-Z technical details, Mermaid architecture/workflow diagrams, and PPO configuration, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Results Summary

All trained models were evaluated over **20 episodes** on the **unwrapped** `LunarLander-v3` environment (so custom shaping bonuses never flatter the evaluation score). An episode score of **200+** is considered solved.

| Experiment | Training Steps | Unwrapped Score (Mean ± Std) | Shaped Score | Mean Ep Length | Outcomes (20 eps) | Solved Rate (>=200) |
|---|---:|---:|---:|---:|---|---:|
| **Random Baseline** | — | `-283.69` (5 eps) | `-283.69` | `101.0` | Crashed | 0% |
| **PPO Baseline** (`none`) | 800,000 | `248.74 ± 24.12` | `248.74` | `356.4` | 20 landed, 0 hover, 0 crash | **100%** |
| **Time Penalty** (`-0.05/frame`) | 800,000 | `243.21 ± 23.08` | `224.85` | `367.3` | 20 landed, 0 hover, 0 crash | **100%** |
| **Hover Hack** (`+1.0/frame` upright & slow) | 400,000 | `-82.63 ± 26.19` | `889.77` | `1000.0` | 0 landed, **20 hover timeout**, 0 crash | 0% |
| **Fixed Shaping** ($\gamma \Phi(s') - \Phi(s) - 0.05$) | 800,000 | `225.65 ± 40.77` | `251.68` | `468.5` | 19 landed, 1 hover, 0 crash | 85% |

![Learning curves and final unwrapped evaluation](outputs/comparison_plot.png)

![Episode trajectory storyboard](outputs/images/behavior_storyboard.jpg)

### Key Takeaway: Reward Hacking vs. Potential-Based Shaping
- **Breaking it (`HoverHackWrapper`)**: Awarding `+1.0` per frame whenever the lander is upright and slow in mid-air makes hovering more lucrative than landing (up to `1,000` frames × `+1.0` = `~1,000` points, while landing terminates the episode). The agent learned to **hover for all 1,000 frames** (`889.77` shaped score) while scoring `-82.63` on the true task.
- **Fixing it (`FixedShapingWrapper`)**: Replacing static state rewards with **potential-based progress** $\gamma \Phi(s') - \Phi(s)$ (rewarding improvement toward the pad, low speed, upright tilt, and leg contact) plus a `-0.05` per-frame time fee eliminates reward hacking and restores clean landings (`225.65` unwrapped score, `0` crashes).

---

## Recorded Clips

| Random Crash | PPO Baseline Landing | Hover Reward Hack | Fixed Shaping Landing |
|---|---|---|---|
| ![Random Crash](outputs/gifs/random_crash.gif) | ![PPO Baseline](outputs/gifs/ppo_baseline.gif) | ![Hover Hack](outputs/gifs/hover_hack.gif) | ![Fixed Shaping](outputs/gifs/fixed_shaping.gif) |

MP4 recordings are also saved in `outputs/videos/`.

---

## Project Structure

```text
.
├── .coderabbit.yaml         # CodeRabbit automated PR review config
├── .github/workflows/ci.yml
├── LICENSE
├── pyproject.toml
├── README.md
├── wrangler.toml            # Cloudflare Workers Static Assets config
├── site/
│   ├── index.html           # Interactive project showcase dashboard
│   └── assets/              # Self-contained GIFs, JPGs, PNGs, and JSON summary
├── src/
│   ├── __init__.py
│   ├── wrappers.py          # TimePenaltyWrapper, HoverHackWrapper, FixedShapingWrapper
│   ├── random_agent.py      # Step 2: Random policy demo & 8-number observation inspector
│   ├── train.py             # Step 3 & 5: PPO training with periodic unwrapped evaluation
│   ├── evaluate.py          # Step 4: Unwrapped evaluation & MP4/GIF recording
│   └── run_experiments.py   # End-to-end experiment runner + comparison plot generator
├── tests/
│   └── test_wrappers.py     # Unit tests for wrappers and evaluation helpers
└── outputs/
    ├── comparison_plot.png
    ├── results_summary.json
    ├── gifs/
    ├── videos/
    ├── metrics/
    └── models/
```

---

## Setup & Usage

This project uses Python 3.11 and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Sync dependencies into .venv
uv sync

# 2. Run unit tests
uv run pytest -v

# 3. Watch a random rocket crash & inspect the 8 observation values
uv run python -m src.random_agent --episodes 3

# 4. Train a single PPO model (shaping: none | time_penalty | hover_hack | fixed_shaping)
uv run python -m src.train --shaping none --timesteps 800000 --n-envs 8

# 5. Evaluate a saved model on unwrapped LunarLander-v3 and record a clip
uv run python -m src.evaluate outputs/models/ppo_baseline/ppo_lunarlander.zip --episodes 20 --gif-path outputs/gifs/demo.gif

# 6. Run the full experiment suite and regenerate plots
uv run python -m src.run_experiments --timesteps 800000 --n-envs 8 --eval-episodes 20
```

---

## CodeRabbit & Cloudflare

- **CodeRabbit PR Reviews** ([.coderabbit.yaml](.coderabbit.yaml)): Configured for automated pull-request reviews on `main`, with custom review instructions for Gymnasium wrappers (`src/wrappers.py`), unwrapped evaluation (`src/evaluate.py`), `tests/`, and `site/`, while ignoring binary artifacts in `outputs/`.
- **Cloudflare Workers Showcase** ([wrangler.toml](wrangler.toml), [site/index.html](site/index.html)): A self-contained static dashboard displaying the evaluation metrics, recorded GIFs, and annotated JPG diagrams. Deploy with:

```powershell
npx wrangler deploy
```
