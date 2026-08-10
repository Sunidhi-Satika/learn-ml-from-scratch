"""
Phase 15: Discount Factor Benchmark & 4-Panel Publication Visualizer

Analyzes the impact of the Discount Factor gamma on the Goat's planning horizon:
- gamma = 0.00: Hyper-myopic goat (only cares about food touching its mouth right now)
- gamma = 0.50: Short-sighted goat (plans 2-3 steps ahead)
- gamma = 0.90: Far-sighted goat (plans 10+ steps ahead)
- gamma = 0.99: Visionary master goat (plans full multi-step routes around predators)

Generates publication-quality figure: `plots/phase_15_reinforcement_learning_benchmark.png`
"""

import os
import sys
import numpy as np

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
from grid_goat_mdp import GridGoatMDP
from value_iteration import value_iteration


def run_discount_experiments(mdp: GridGoatMDP, gammas: list) -> dict:
    """Runs Value Iteration across multiple discount factors."""
    results = {}
    for g in gammas:
        V, policy, deltas = value_iteration(mdp, gamma=g, theta=1e-6)
        results[g] = {
            "V": V,
            "policy": policy,
            "deltas": deltas,
            "start_val": V[mdp.pos_to_state((0, 0))],
            "iterations": len(deltas),
        }
        print(f"Gamma = {g:.2f} -> Start Tile (0,0) Value: {results[g]['start_val']:+6.2f} (Converged in {len(deltas):02d} iters)")
    return results


def plot_reinforcement_learning_benchmark(mdp: GridGoatMDP, results: dict, output_dir: str):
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
    # Panel 1: Optimal Value Function Heatmap V*(s) for gamma=0.95
    # -------------------------------------------------------------------------
    V_95 = results[0.95]["V"].reshape((mdp.rows, mdp.cols))
    
    # Create mask for obstacles and terminals
    V_display = V_95.copy()
    V_display[mdp.tiger_pos] = -50.0  # Show tiger penalty visually
    V_display[mdp.grass_pos] = 40.0   # Show grass reward visually

    im = ax1.imshow(V_display, cmap="viridis", interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_COLOR)
    cbar.set_label("State Value V*(s)", color=TEXT_COLOR)

    # Annotate grid cells
    for r in range(mdp.rows):
        for c in range(mdp.cols):
            pos = (r, c)
            if pos == mdp.grass_pos:
                ax1.text(c, r, "GRASS\n+40.0", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            elif pos == mdp.tiger_pos:
                ax1.text(c, r, "TIGER\n-50.0", ha="center", va="center", color="#ff6b6b", fontweight="bold", fontsize=8.5)
            elif mdp.is_obstacle(pos):
                ax1.text(c, r, "WALL", ha="center", va="center", color="#a0aec0", fontweight="bold", fontsize=8.5)
            else:
                val = V_95[r, c]
                ax1.text(c, r, f"{val:+.1f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")

    ax1.set_xticks(range(mdp.cols))
    ax1.set_yticks(range(mdp.rows))
    ax1.set_title("1. Optimal State-Value Heatmap V*(s) (gamma = 0.95)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.grid(False)

    # -------------------------------------------------------------------------
    # Panel 2: Optimal Policy Decision Vector Field pi*(s)
    # -------------------------------------------------------------------------
    policy_95 = results[0.95]["policy"].reshape((mdp.rows, mdp.cols))
    ax2.imshow(np.zeros((mdp.rows, mdp.cols)), cmap="gray", vmin=0, vmax=1, alpha=0.3)

    # Arrow offsets: UP(0, -0.3), RIGHT(0.3, 0), DOWN(0, 0.3), LEFT(-0.3, 0)
    arrow_dx = [0, 0.35, 0, -0.35]
    arrow_dy = [-0.35, 0, 0.35, 0]

    for r in range(mdp.rows):
        for c in range(mdp.cols):
            pos = (r, c)
            if pos == mdp.grass_pos:
                ax2.scatter(c, r, s=250, color="#2ecc71", marker="*", zorder=5)
                ax2.text(c, r - 0.28, "GRASS", ha="center", color="#2ecc71", fontweight="bold", fontsize=8.5)
            elif pos == mdp.tiger_pos:
                ax2.scatter(c, r, s=200, color="#e74c3c", marker="X", zorder=5)
                ax2.text(c, r - 0.28, "TIGER", ha="center", color="#e74c3c", fontweight="bold", fontsize=8.5)
            elif mdp.is_obstacle(pos):
                ax2.scatter(c, r, s=200, color="#718096", marker="s", zorder=5)
                ax2.text(c, r, "WALL", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            else:
                act = policy_95[r, c]
                dx = arrow_dx[act]
                dy = arrow_dy[act]
                ax2.arrow(c, r, dx, dy, head_width=0.18, head_length=0.14, fc="#38bdf8", ec="white", linewidth=0.8, zorder=4)

    # Mark starting goat
    ax2.scatter(0, 0, s=220, color="#f1c40f", marker="o", edgecolors="white", linewidth=1.5, zorder=6)
    ax2.text(0, 0.35, "GOAT (Start)", ha="center", color="#f1c40f", fontweight="bold", fontsize=8)

    ax2.set_xticks(range(mdp.cols))
    ax2.set_yticks(range(mdp.rows))
    ax2.set_title("2. Optimal Policy Vector Field pi*(s) (Routing Around Danger)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.grid(True, color="#2d3748", linestyle="--", alpha=0.5)

    # -------------------------------------------------------------------------
    # Panel 3: The Discount Factor (gamma) Spectrum (The Patience Dial)
    # -------------------------------------------------------------------------
    gammas_tested = list(results.keys())
    start_values = [results[g]["start_val"] for g in gammas_tested]
    bar_colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71"]
    gamma_labels = [f"gamma = {g:.2f}\n" + ("(Hyper-Myopic)" if g==0 else ("(Short-Sighted)" if g==0.5 else ("(Far-Sighted)" if g==0.9 else "(Visionary)"))) for g in gammas_tested]

    bars = ax3.bar(gamma_labels, start_values, color=bar_colors, width=0.55, edgecolor="white", linewidth=0.8)
    ax3.set_ylabel("Starting Tile (0,0) State Value V(0,0)", color=TEXT_COLOR)
    ax3.set_title("3. The Discount Factor (gamma) Spectrum: Goat's Patience Dial", fontsize=11, fontweight="bold", color="#f8fafc")
    ax3.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")

    for bar, val in zip(bars, start_values):
        height = bar.get_height()
        va_pos = "bottom" if height >= 0 else "top"
        offset = 0.8 if height >= 0 else -1.8
        ax3.text(bar.get_x() + bar.get_width() / 2.0, height + offset, f"{val:+.2f}", ha="center", va=va_pos, color=TEXT_COLOR, fontweight="bold", fontsize=9)
    ax3.set_ylim(min(start_values) - 3, max(start_values) * 1.25)

    # -------------------------------------------------------------------------
    # Panel 4: Bellman Value Iteration Convergence (Delta Contraction)
    # -------------------------------------------------------------------------
    for g, col in zip([0.50, 0.90, 0.95, 0.99], ["#f39c12", "#3498db", "#a855f7", "#2ecc71"]):
        if g in results:
            deltas = results[g]["deltas"]
            ax4.plot(range(1, len(deltas) + 1), deltas, color=col, linewidth=2.0, label=f"gamma={g:.2f} ({len(deltas)} iters)")

    ax4.set_yscale("log")
    ax4.set_xlabel("Iteration (k)", color=TEXT_COLOR)
    ax4.set_ylabel("Max Bellman Error (Delta = ||V_k+1 - V_k||_inf)", color=TEXT_COLOR)
    ax4.set_title("4. Bellman Contraction Convergence (Exponential Error Decay)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax4.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    out_path = os.path.join(output_dir, "phase_15_reinforcement_learning_benchmark.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\n -> Saved Phase 15 Publication Plot to:\n    {out_path}")


def main():
    print("=" * 80)
    print("PHASE 15: DISCOUNT FACTOR BENCHMARK & PUBLICATION PLOT GENERATOR")
    print("=" * 80)

    mdp = GridGoatMDP()
    gammas = [0.00, 0.50, 0.90, 0.95, 0.99]
    print(f"Solving MDP across {len(gammas)} Discount Factors: {gammas}...\n")

    results = run_discount_experiments(mdp, gammas)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGenerating Phase 15 Publication Plot...")
    plot_reinforcement_learning_benchmark(mdp, results, plots_dir)


if __name__ == "__main__":
    main()
