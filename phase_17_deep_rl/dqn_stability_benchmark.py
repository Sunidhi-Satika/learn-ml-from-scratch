"""
Phase 17: Deep Q-Network (DQN) Stability Benchmark & 4-Panel Publication Visualizer

Rigorous benchmark comparing 3 Deep RL Architectures:
1. 🔴 Naive DQN (No Buffer, No Target Net): Suffers sequential correlation & moving target instability.
2. 🟡 DQN with Replay Buffer Only (No Target Net): Breaks correlation, but suffers target chasing oscillations.
3. 🟢 Full Nature DQN (Replay Buffer + Target Net 🥇): Combines both for rock-solid convergence!

Generates publication-quality figure: `plots/phase_17_dqn_benchmark.png`
"""

import os
import sys
import numpy as np
import torch

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_15_reinforcement_learning")))
from grid_goat_mdp import GridGoatMDP
from dqn_agent import DQNAgent
from train_dqn import train_dqn


def run_dqn_stability_battle(num_episodes: int = 300) -> dict:
    """Trains 3 DQN variants to benchmark stability mechanisms."""
    mdp = GridGoatMDP()

    configs = {
        "Naive DQN": {
            "use_target_net": False,
            "buffer_capacity": 64,  # Tiny buffer (near-sequential)
            "batch_size": 16,
            "target_sync_freq": 1,
            "color": "#e74c3c",
            "desc": "No Buffer, No Target Net (Correlated & Chasing Target)",
        },
        "Buffer Only": {
            "use_target_net": False,
            "buffer_capacity": 10000,
            "batch_size": 64,
            "target_sync_freq": 1,
            "color": "#f39c12",
            "desc": "Replay Buffer Only (No Target Net: Chasing Target)",
        },
        "Full Nature DQN": {
            "use_target_net": True,
            "buffer_capacity": 10000,
            "batch_size": 64,
            "target_sync_freq": 150,
            "color": "#2ecc71",
            "desc": "Replay Buffer + Target Net [DeepMind 2015] (Optimal)",
        },
    }

    results = {}
    for name, cfg in configs.items():
        print(f"\n--- Training {name}: {cfg['desc']} ---")
        agent = DQNAgent(
            state_dim=6,
            num_actions=4,
            hidden_dim=64,
            learning_rate=1e-3,
            gamma=0.95,
            buffer_capacity=cfg["buffer_capacity"],
            batch_size=cfg["batch_size"],
            use_target_net=cfg["use_target_net"],
        )
        history = train_dqn(
            mdp=mdp,
            agent=agent,
            num_episodes=num_episodes,
            target_sync_freq=cfg["target_sync_freq"],
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.99,
            seed=42,
        )
        results[name] = {
            "history": history,
            "agent": agent,
            "color": cfg["color"],
            "desc": cfg["desc"],
        }

    return results, mdp


def rolling_mean(arr: list, window: int = 20) -> np.ndarray:
    """Computes moving average with edge padding."""
    res = np.convolve(arr, np.ones(window) / window, mode="valid")
    pad = np.full(window - 1, res[0])
    return np.concatenate([pad, res])


def plot_dqn_benchmark(mdp: GridGoatMDP, results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 11), facecolor=BG_DARK)

    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(CARD_DARK)
        ax.tick_params(colors=TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d3748")

    # -------------------------------------------------------------------------
    # Panel 1: Stability Battle (300-Episode Rolling Mean Reward)
    # -------------------------------------------------------------------------
    for name, data in results.items():
        raw_rewards = data["history"]["reward"]
        smooth_rew = rolling_mean(raw_rewards, window=25)
        lw = 2.4 if "Full Nature" in name else 1.8
        ax1.plot(range(len(raw_rewards)), smooth_rew, color=data["color"], linewidth=lw, label=f"{name}: {data['desc']}")

    ax1.set_xlabel("Training Episode", color=TEXT_COLOR)
    ax1.set_ylabel("Rolling Mean Episode Reward (Window=25)", color=TEXT_COLOR)
    ax1.set_title("1. Deep RL Stability Battle (Learning Curves across 300 Episodes)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 2: Huber TD Loss Decay (Log-Scale)
    # -------------------------------------------------------------------------
    for name, data in results.items():
        losses = data["history"]["loss"]
        non_zero_losses = [max(1e-4, l) for l in losses]
        smooth_loss = rolling_mean(non_zero_losses, window=20)
        ax2.plot(range(len(smooth_loss)), smooth_loss, color=data["color"], linewidth=1.8, label=name)

    ax2.set_yscale("log")
    ax2.set_xlabel("Training Episode", color=TEXT_COLOR)
    ax2.set_ylabel("Huber TD Loss (Smooth L1)", color=TEXT_COLOR)
    ax2.set_title("2. Huber TD Loss Convergence (Error Gradient Descent)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax2.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 3: Path Efficiency (Steps to Goal)
    # -------------------------------------------------------------------------
    names = list(results.keys())
    step_colors = [results[n]["color"] for n in names]
    late_steps = [np.mean(results[n]["history"]["steps"][-50:]) for n in names]

    bars3 = ax3.bar(names, late_steps, color=step_colors, width=0.45, edgecolor="white", linewidth=0.8)
    ax3.set_ylabel("Late Training Steps to Goal (Lower is Better)", color=TEXT_COLOR)
    ax3.set_title("3. Late Path Efficiency (Geodesic Shortest Path)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax3.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")
    ax3.set_xticks(range(len(names)))
    ax3.set_xticklabels(["Naive DQN\n(No Buffer/Target)", "Buffer Only\n(No Target Net)", "Full Nature DQN\n(Buffer + Target Net)"], color=TEXT_COLOR, fontsize=9)

    for bar, val in zip(bars3, late_steps):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{val:.1f} steps", ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=9)
    ax3.set_ylim(0, max(late_steps) * 1.3 + 2)

    # -------------------------------------------------------------------------
    # Panel 4: Success Rate vs Total Tiger Deaths
    # -------------------------------------------------------------------------
    success_rates = []
    total_deaths = []
    for n in names:
        recent_grass = results[n]["history"]["grass_collected"][-50:]
        success_rates.append((sum(recent_grass) / len(recent_grass)) * 100.0)
        total_deaths.append(sum(results[n]["history"]["tiger_deaths"]))

    x = np.arange(len(names))
    width = 0.35

    ax4_twin = ax4.twinx()
    ax4_twin.tick_params(colors=TEXT_COLOR)
    ax4_twin.spines["right"].set_color("#2d3748")
    ax4_twin.spines["left"].set_color("#2d3748")
    ax4_twin.spines["top"].set_color("#2d3748")
    ax4_twin.spines["bottom"].set_color("#2d3748")

    rects1 = ax4.bar(x - width/2, success_rates, width, label="Grass Success Rate (%)", color="#2ecc71", edgecolor="white", linewidth=0.8)
    rects2 = ax4_twin.bar(x + width/2, total_deaths, width, label="Total Tiger Deaths", color="#e74c3c", edgecolor="white", linewidth=0.8)

    ax4.set_ylabel("Final Grass Success Rate (%)", color="#2ecc71", fontweight="bold")
    ax4_twin.set_ylabel("Total Lifetime Tiger Deaths", color="#e74c3c", fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(["Naive DQN", "Buffer Only", "Full Nature DQN"], color=TEXT_COLOR, fontsize=9)
    ax4.set_title("4. Final Success Rate vs Lifetime Tiger Mortality", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")
    ax4.set_ylim(0, 115)
    ax4_twin.set_ylim(0, max(total_deaths) * 1.35 + 5)

    for rect in rects1:
        h = rect.get_height()
        ax4.text(rect.get_x() + rect.get_width()/2., h + 2, f"{h:.1f}%", ha="center", va="bottom", color="#2ecc71", fontweight="bold", fontsize=8.5)
    for rect in rects2:
        h = rect.get_height()
        ax4_twin.text(rect.get_x() + rect.get_width()/2., h + 1, f"{int(h)} deaths", ha="center", va="bottom", color="#e74c3c", fontweight="bold", fontsize=8.5)

    out_path = os.path.join(output_dir, "phase_17_dqn_benchmark.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\n -> Saved Phase 17 Publication Plot to:\n    {out_path}")


def main():
    print("=" * 80)
    print("PHASE 17: DQN STABILITY BENCHMARK & PUBLICATION PLOT GENERATOR")
    print("=" * 80)

    results, mdp = run_dqn_stability_battle(num_episodes=300)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGenerating Phase 17 Publication Plot...")
    plot_dqn_benchmark(mdp, results, plots_dir)


if __name__ == "__main__":
    main()
