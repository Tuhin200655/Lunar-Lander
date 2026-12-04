# Lunar Lander RL: A-to-Z Architecture, Workflows & Technical Deep Dive

This document provides a complete end-to-end reference for the **Lunar Lander RL & Reward Shaping** project—covering system architecture, reinforcement learning theory, PPO network design, reward-shaping math, execution workflows, evaluation methodology, and engineering lessons learned.

---

## 1. System Architecture

The codebase is organized into modular layers separating environment wrappers, training, evaluation/recording, experiment orchestration, and automated testing.

```mermaid
flowchart TB
    subgraph EnvLayer["Environment & Reward Shaping Layer (src/wrappers.py)"]
        GYM["Gymnasium LunarLander-v3 (Box2D)"]
        TP["TimePenaltyWrapper (-0.05/frame)"]
        HH["HoverHackWrapper (+1.0/frame upright & slow)"]
        FS["FixedShapingWrapper (gamma*phi(s') - phi(s) - 0.05)"]
        GYM --> TP
        GYM --> HH
        GYM --> FS
    end

    subgraph TrainLayer["Training Layer (src/train.py)"]
        VEC["make_vec_env (n_envs=8)"]
        PPO["Stable-Baselines3 PPO (MlpPolicy)"]
        CB["UnwrappedEvalCallback (periodic eval)"]
        VEC --> PPO
        PPO --> CB
    end

    subgraph EvalLayer["Evaluation & Media Layer (src/evaluate.py)"]
        UNWRAP["Unwrapped LunarLander-v3 (20 eps)"]
        CLS["classify_episode (landed / hovered_timeout / crashed)"]
        REC["RecordVideo (MP4) + imageio (GIF)"]
        UNWRAP --> CLS
        UNWRAP --> REC
    end

    subgraph OrchLayer["Orchestration & Artifacts (src/run_experiments.py)"]
        RAND["random_agent.py (Random Baseline)"]
        PLOT["matplotlib (comparison_plot.png)"]
        JSON["results_summary.json & *_history.json"]
    end

    EnvLayer --> TrainLayer
    PPO -->|"ppo_lunarlander.zip"| EvalLayer
    OrchLayer --> TrainLayer
    OrchLayer --> EvalLayer
    EvalLayer --> PLOT
    EvalLayer --> JSON
```

---

## 2. Reinforcement Learning Loop & Observation/Action Space

`LunarLander-v3` runs a Box2D physics simulation at **50 frames per second**, with a hard episode horizon of **1,000 frames**.

```mermaid
sequenceDiagram
    participant Env as LunarLander-v3 (Box2D)
    participant Wrap as Reward Wrapper
    participant Agent as PPO Policy (MlpPolicy)

    Env->>Wrap: obs (8 floats), raw_reward, terminated, truncated
    Wrap->>Wrap: Compute shaping_delta (0, -0.05, +1.0, or progress)
    Wrap->>Agent: obs (8 floats), shaped_reward
    Agent->>Agent: Actor MLP -> action distribution
    Agent->>Env: action in {0, 1, 2, 3}
```

### Observation Vector (`Box(8,)`, `float32`)

![LunarLander-v3 State and Action Space Overview](outputs/images/environment_overview.jpg)

The agent never receives pixel frames—only these 8 state variables:

| Index | Variable | Meaning |
|---:|---|---|
| 1 | `x_pos` | Horizontal offset from landing pad (`0.0` = centered) |
| 2 | `y_pos` | Vertical height above pad |
| 3 | `vx` | Horizontal velocity |
| 4 | `vy` | Vertical velocity |
| 5 | `angle` | Lander tilt in radians (`0.0` = upright) |
| 6 | `angular_vel` | Angular velocity (spin rate) |
| 7 | `left_leg` | Left leg ground contact (`0` or `1`) |
| 8 | `right_leg` | Right leg ground contact (`0` or `1`) |

### Action Space (`Discrete(4)`)
- `0`: Do nothing
- `1`: Fire left orientation engine (`-0.03` fuel cost)
- `2`: Fire main engine (`-0.30` fuel cost)
- `3`: Fire right orientation engine (`-0.03` fuel cost)

### Built-in Reward Function
Every frame computes a state quality score:

$$\text{score}(s) = -100\sqrt{x^2 + y^2} - 100\sqrt{v_x^2 + v_y^2} - 100|\theta| + 10(\text{leg}_L + \text{leg}_R)$$

The per-step built-in reward is $\text{score}(s') - \text{score}(s) - \text{fuel\_cost}$, replaced on the terminal frame by **`+100`** (safe landing) or **`-100`** (crash). An episode score of **`200+`** is considered solved.

---

## 3. PPO Algorithm & Neural Network Architecture

The agent uses **Proximal Policy Optimization (PPO)** from `stable-baselines3` (`MlpPolicy`) running on PyTorch CPU.

```mermaid
flowchart LR
    OBS["Observation (8 floats)"] --> H1A["Actor Linear(8, 64) + Tanh"]
    OBS --> H1C["Critic Linear(8, 64) + Tanh"]
    H1A --> H2A["Actor Linear(64, 64) + Tanh"]
    H1C --> H2C["Critic Linear(64, 64) + Tanh"]
    H2A --> ACT["Action Logits (4 actions)"]
    H2C --> VAL["State Value V(s) (1 scalar)"]
```

### Training Configuration (`src/train.py`)
| Parameter | Value | Purpose |
|---|---|---|
| `policy` | `MlpPolicy` | 2×64 actor-critic MLP |
| `n_envs` | `8` (`4` for `hover_hack`) | Parallel rollout collection via `make_vec_env` |
| `n_steps` | `1024` | Steps per environment per rollout (`8,192` batch transitions) |
| `batch_size` | `64` | Minibatch size for SGD updates |
| `n_epochs` | `4` | PPO gradient epochs per rollout |
| `learning_rate` | `3e-4` | Adam optimizer step size |
| `gamma` | `0.999` | Discount factor for long-horizon landing |
| `gae_lambda` | `0.98` | Generalized Advantage Estimation smoothing |
| `ent_coef` | `0.01` | Entropy bonus to encourage exploration |

---

## 4. Reward Shaping & Reward Hacking Workflows

All shaping logic lives in `src/wrappers.py` as `gymnasium.Wrapper` subclasses, keeping `LunarLander-v3` unmodified.

```mermaid
flowchart TD
    START["Step (obs, raw_reward)"] --> MODE{"Shaping Mode"}
    MODE -->|"none"| R0["reward = raw_reward"]
    MODE -->|"time_penalty"| R1["reward = raw_reward - 0.05"]
    MODE -->|"hover_hack"| CHECK{"upright & slow & airborne?"}
    CHECK -->|"Yes"| R2A["reward = raw_reward + 1.0"]
    CHECK -->|"No"| R2B["reward = raw_reward"]
    MODE -->|"fixed_shaping"| POT["progress = gamma*phi(s') - phi(s)"]
    POT --> R3["reward = raw_reward + progress - 0.05"]
```

### Wrapper Specifications
1. **`TimePenaltyWrapper`** (`time_penalty`):
   - Adds `-0.05` every frame so taking longer costs points.
2. **`HoverHackWrapper`** (`hover_hack` — intentional failure mode):
   - Adds `+1.0` every frame when `|angle| < 0.25`, `|vx| < 0.25`, `|vy| < 0.25`, `y_pos > 0.05`, and both legs are off the ground.
   - **Why it breaks**: Landing ends the episode and stops the `+1.0/frame` stream, whereas hovering for 1,000 frames yields up to ~1,000 bonus points. PPO learns to hover indefinitely (`889.77` shaped score vs `-82.63` unwrapped).
3. **`FixedShapingWrapper`** (`fixed_shaping` — the fix):
   - Defines potential $\Phi(s) = 10.0 \cdot \left(-\sqrt{x^2 + y^2} - 0.5\sqrt{v_x^2 + v_y^2} - 0.5(|\theta| + 0.2|\omega|) + 0.25(\text{leg}_L + \text{leg}_R)\right)$.
   - Rewards **progress** $\gamma \Phi(s') - \Phi(s)$ ($\gamma = 0.99$) minus a `-0.05` per-frame time fee.
   - **Note on discount factor**: `FixedShapingWrapper` uses $\gamma = 0.99$ while `PPO` uses `gamma = 0.999`. Strictly, Ng et al. (1999) policy invariance requires $\gamma_{\text{shaping}} = \gamma_{\text{PPO}}$; at $\gamma = 0.99$ and large negative potentials ($\Phi = -10$), $\gamma\Phi - \Phi = +0.10$ exceeds the `-0.05` fee, though near the pad ($\Phi \approx -2$) the net idling reward is negative (`+0.02 - 0.05 = -0.03`).
   - **Terminal boundary fix**: Zeroing $\Phi(s') = 0$ on `terminated=True` gave a positive potential jump on early crashes; setting `progress_bonus = 0.0` on `terminated=True` (while preserving $\Phi(s')$ on `truncated=True` for bootstrapping) avoids terminal-state leaks and eliminated crashes (`0/20` crashed).

---

## 5. End-to-End Execution & Evaluation Workflow

```mermaid
flowchart LR
    A["1. Random Baseline (src/random_agent.py)"] --> B["2. Train PPO Variants (src/train.py)"]
    B --> C["3. Periodic Unwrapped Eval (UnwrappedEvalCallback)"]
    C --> D["4. Save Model & History (outputs/models, outputs/metrics)"]
    D --> E["5. Final Unwrapped Eval 20 eps (src/evaluate.py)"]
    E --> F["6. Record MP4 & GIF + Plot (outputs/videos, outputs/gifs, comparison_plot.png)"]
```

### Why Unwrapped Evaluation Matters
During evaluation (`src/evaluate.py`), **no shaping wrapper is applied** (or `raw_reward` is tracked separately from `shaped_reward`). This prevents custom shaping bonuses from flattering a broken policy and exposes reward hacking immediately.

### Observed Experiment Results

![Episode Trajectory Comparison Across Policies](outputs/images/behavior_storyboard.jpg)

![Shaped vs Unwrapped Score and Episode Duration](outputs/images/shaping_comparison.jpg)

| Experiment | Steps | Unwrapped Score (Mean ± Std) | Shaped Score | Mean Length | Outcomes (20 eps) | Solved (>=200) |
|---|---:|---:|---:|---:|---|---:|
| Random Baseline (5 eps) | — | `-283.69` | `-283.69` | `101.0` | Crashed | 0% |
| PPO Baseline (`none`) | 800,000 | `248.74 ± 24.12` | `248.74` | `356.4` | 20 landed, 0 hover, 0 crash | 100% |
| Time Penalty (`-0.05/frame`) | 800,000 | `243.21 ± 23.08` | `224.85` | `367.3` | 20 landed, 0 hover, 0 crash | 100% |
| Hover Hack (`+1.0/frame`) | 400,000 | `-82.63 ± 26.19` | `889.77` | `1000.0` | 0 landed, 20 hover timeout, 0 crash | 0% |
| Fixed Shaping | 800,000 | `225.65 ± 40.77` | `251.68` | `468.5` | 19 landed, 1 hover timeout, 0 crash | 85% |

---

## 6. Testing & CI/CD Pipeline

```mermaid
flowchart LR
    PUSH["git push / PR to main"] --> GHA["GitHub Actions (ubuntu-latest)"]
    GHA --> UV["astral-sh/setup-uv + uv sync --locked"]
    UV --> PYTEST["uv run pytest -v (6 unit tests)"]
```

### Unit Test Coverage (`tests/test_wrappers.py`)
- `test_time_penalty_wrapper_subtracts_per_step`: Verifies exact `-0.05` penalty and `raw_reward` tracking.
- `test_hover_hack_wrapper_rewards_upright_slow_airborne`: Verifies `+1.0` bonus when upright, slow, and airborne.
- `test_hover_hack_wrapper_no_bonus_when_landed`: Verifies `0.0` bonus once legs touch the ground.
- `test_fixed_shaping_wrapper_rewards_progress_not_hovering`: Verifies positive reward for approaching the pad and negative reward for hovering near the pad.
- `test_make_lunar_lander_env_and_format_observation`: Verifies `LunarLander-v3` creation, 8-float observation formatting, and invalid mode error handling.
- `test_classify_episode_outcomes`: Verifies `landed`, `hovered_timeout`, and `crashed` classification.

---

## 7. Repository File Map

| Path | Role |
|---|---|
| `src/__init__.py` | Package marker |
| `src/wrappers.py` | Observation/action specs and `TimePenaltyWrapper`, `HoverHackWrapper`, `FixedShapingWrapper` |
| `src/random_agent.py` | Random policy baseline, 8-number observation inspector, crash GIF/MP4 recorder |
| `src/train.py` | Vectorized PPO training + `UnwrappedEvalCallback` + history JSON export |
| `src/evaluate.py` | Unwrapped 20-episode evaluation, outcome classification, MP4/GIF recording |
| `src/run_experiments.py` | End-to-end experiment suite runner + `comparison_plot.png` generator |
| `src/generate_visuals.py` | Generates annotated `.jpg` overview, storyboard, and comparison figures |
| `tests/test_wrappers.py` | Unit tests for wrappers, environment factory, and outcome classifier |
| `outputs/images/` | Annotated `.jpg` figures (`environment_overview.jpg`, `behavior_storyboard.jpg`, `shaping_comparison.jpg`) |
| `outputs/models/` | Saved SB3 `.zip` checkpoints (`ppo_baseline`, `time_penalty`, `hover_hack`, `fixed_shaping`) |
| `outputs/metrics/` | Training evaluation histories (`*_history.json`) |
| `outputs/gifs/` & `outputs/videos/` | Recorded GIF and MP4 clips for all baselines and experiments |
| `outputs/results_summary.json` | Aggregated evaluation metrics across all experiments |
| `outputs/comparison_plot.png` | 2-panel learning curve and final unwrapped score chart |
| `.github/workflows/ci.yml` | GitHub Actions workflow running `uv sync --locked` and `uv run pytest -v` |
| `pyproject.toml` & `uv.lock` | Reproducible Python 3.11 dependency specification |
| `README.md` | Project overview, results table, GIFs, and quickstart commands |
