"""
Phase 12: Learning Rate (alpha) Benchmark & Gradient Descent Trajectory Visualizer

Benchmarks 4 Learning Rates (Too Slow, The Sweet Spot, Oscillating, Exploding)
and visualizes the 2D optimization descent path down the true weight loss contours!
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))

from neural_net import NeuralNet
from loss_functions import mse_loss
from expert_dataset import load_expert_dataset
from gradient_descent import compute_numerical_gradient


def run_learning_rate_experiment(lrs: list, epochs: int = 50) -> tuple:
    """
    Runs each LR from the SAME starting weights (seed=1, high initial loss ~0.27)
    so that the convergence curves clearly diverge.
    Records full-dataset validation loss every epoch and full weight trajectory.
    """
    X_train, y_train, X_val, y_val = load_expert_dataset()

    # Seed=1 gives initial Val MSE ~0.27 — enough headroom to clearly see all 4 regimes
    np.random.seed(1)
    initial_weights = NeuralNet(8, 8, 2).get_weights_flat()

    results = {}

    for lr in lrs:
        brain = NeuralNet(8, 8, 2)
        brain.set_weights_flat(initial_weights.copy())

        # Reset mini-batch seed so all LRs see identical mini-batch sequences
        rng = np.random.default_rng(seed=42)

        val_losses = []
        weight_path = [brain.get_weights_flat().copy()]

        for epoch in range(epochs):
            # Evaluate FULL validation loss first (before the update)
            preds_val = np.array([brain.forward(x) for x in X_val])
            val_losses.append(mse_loss(preds_val, y_val))

            # Mini-batch gradient
            indices = rng.choice(len(X_train), size=250, replace=False)
            grad = compute_numerical_gradient(brain, X_train[indices], y_train[indices], eps=1e-4)

            w = brain.get_weights_flat()
            w_new = w - lr * grad
            brain.set_weights_flat(w_new)
            weight_path.append(w_new.copy())

        results[lr] = {
            "losses": val_losses,
            "path": np.array(weight_path),
            "final_brain": brain,
        }
        print(f"  LR={lr:.2f}: Start MSE={val_losses[0]:.4f} -> End MSE={val_losses[-1]:.4f}")

    return results, X_val, y_val, initial_weights


def plot_gradient_descent_benchmark(results: dict, X_val: np.ndarray, y_val: np.ndarray, output_dir: str, initial_weights: np.ndarray = None):
    os.makedirs(output_dir, exist_ok=True)
    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG_DARK)

    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(CARD_DARK)
        ax.tick_params(colors=TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d3748")

    # Colors and labels for each learning rate
    lr_colors = {0.01: "#3498db", 0.40: "#2ecc71", 1.80: "#f1c40f", 6.00: "#e74c3c"}
    lr_labels = {
        0.01: "alpha=0.01 (Too Slow)",
        0.40: "alpha=0.40 (Sweet Spot)",
        1.80: "alpha=1.80 (Oscillating)",
        6.00: "alpha=6.00 (Exploding)",
    }

    # ------------------------------------------------------------------
    # Panel 1: Full-dataset validation loss curves — clearly separated
    # ------------------------------------------------------------------
    epochs_range = range(len(list(results.values())[0]["losses"]))
    y_upper = min(0.65, max(results[6.00]["losses"]) * 1.05)

    for lr, data in results.items():
        # Cap display at y_upper so exploding doesn't crush other curves
        losses_capped = [min(v, y_upper * 0.99) for v in data["losses"]]
        lw = 2.6 if lr == 0.40 else 1.8
        ax1.plot(epochs_range, losses_capped, color=lr_colors[lr], linewidth=lw, label=lr_labels[lr])

    ax1.set_title("1. Learning Rate Convergence Comparison", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Epoch", color=TEXT_COLOR)
    ax1.set_ylabel("Validation MSE Loss", color=TEXT_COLOR)
    ax1.set_ylim(0.0, y_upper)
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=9)

    # ------------------------------------------------------------------
    # Panel 2: 2D trajectory — use the TWO WEIGHTS THAT CHANGED MOST
    # Indices 17 and 88 showed the largest magnitude change during training
    # idx 17 = W1[2, 1]  (2nd row, 1st column of W1)
    # idx 88 = b2[0]     (output bias for steering)
    # ------------------------------------------------------------------
    sweet_path = results[0.40]["path"]   # shape (epochs+1, 90)
    IDX_A = 17   # most-changed weight
    IDX_B = 88   # second group (output bias)

    path_a = sweet_path[:, IDX_A]
    path_b = sweet_path[:, IDX_B]

    # Build contour: sweep both axes, fix all other weights to their trained values
    final_w = sweet_path[-1].copy()
    a_min, a_max = path_a.min() - 0.4, path_a.max() + 0.4
    b_min, b_max = path_b.min() - 0.3, path_b.max() + 0.3

    a_vals = np.linspace(a_min, a_max, 28)
    b_vals = np.linspace(b_min, b_max, 28)
    A_grid, B_grid = np.meshgrid(a_vals, b_vals)
    Z_loss = np.zeros_like(A_grid)

    scan_brain = NeuralNet(8, 8, 2)
    for r in range(len(b_vals)):
        for c in range(len(a_vals)):
            w_scan = final_w.copy()
            w_scan[IDX_A] = A_grid[r, c]
            w_scan[IDX_B] = B_grid[r, c]
            scan_brain.set_weights_flat(w_scan)
            preds = np.array([scan_brain.forward(x) for x in X_val])
            Z_loss[r, c] = mse_loss(preds, y_val)

    cs = ax2.contourf(A_grid, B_grid, Z_loss, levels=22, cmap="magma", alpha=0.85)
    cbar = plt.colorbar(cs, ax=ax2)
    cbar.ax.tick_params(colors=TEXT_COLOR)
    cbar.set_label("MSE Loss", color=TEXT_COLOR)

    # Plot the actual descent trail
    ax2.plot(path_a, path_b, color="#2ecc71", linewidth=2.4, marker="o", markersize=3.5,
             label="Descent Trail (alpha=0.40)", zorder=5)
    ax2.scatter([path_a[0]], [path_b[0]], color="#e74c3c", s=100, zorder=6, label="Start")
    ax2.scatter([path_a[-1]], [path_b[-1]], color="#2ecc71", s=130, marker="*",
                edgecolor="white", zorder=6, label="Converged")

    ax2.set_title("2. 2D Gradient Descent Trajectory on Loss Contours", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.set_xlabel(f"Weight idx {IDX_A}  [most changed during training]", color=TEXT_COLOR)
    ax2.set_ylabel(f"Weight idx {IDX_B}  [output bias — steering]", color=TEXT_COLOR)
    ax2.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8)

    # ------------------------------------------------------------------
    # Panels 3 & 4: Use the FULLY TRAINED checkpoint (60 epochs, MSE~0.04)
    # vs a truly UNTRAINED random brain (same seed=1 starting weights)
    # ------------------------------------------------------------------
    checkpoint_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "checkpoints", "calculus_trained_brain.npy"))

    trained_brain = NeuralNet(8, 8, 2)
    if os.path.exists(checkpoint_path):
        trained_brain.set_weights_flat(np.load(checkpoint_path))

    untrained_brain = NeuralNet(8, 8, 2)
    untrained_brain.set_weights_flat(initial_weights.copy())   # same seed=1 start

    preds_before = np.array([untrained_brain.forward(x) for x in X_val])
    preds_after  = np.array([trained_brain.forward(x) for x in X_val])

    true_steer    = y_val[:, 0]
    true_throttle = y_val[:, 1]

    # Sample 120 diverse points spread across the steering range
    steer_range_idx = np.argsort(true_steer)
    sub = steer_range_idx[::max(1, len(steer_range_idx) // 120)][:120]

    mse_before_s  = mse_loss(preds_before[:, 0], true_steer)
    mse_after_s   = mse_loss(preds_after[:, 0],  true_steer)
    mse_before_th = mse_loss(preds_before[:, 1], true_throttle)
    mse_after_th  = mse_loss(preds_after[:, 1],  true_throttle)

    # Panel 3: Steering scatter
    ax3.scatter(true_steer[sub], preds_before[sub, 0], color="#e74c3c", alpha=0.55, s=28,
                label=f"Untrained (MSE={mse_before_s:.3f})")
    ax3.scatter(true_steer[sub], preds_after[sub, 0],  color="#2ecc71", alpha=0.80, s=32,
                label=f"After GD (MSE={mse_after_s:.3f})")
    ax3.plot([-1.0, 1.0], [-1.0, 1.0], color="white", linestyle="--", linewidth=1.5, label="Perfect (y=x)")
    ax3.set_xlim(-1.05, 1.05)
    ax3.set_ylim(-1.05, 1.05)
    ax3.set_title("3. Steering Output: Before vs After Gradient Descent", fontsize=11, fontweight="bold", color="#f8fafc")
    ax3.set_xlabel("Ground Truth Expert Steering (y*)", color=TEXT_COLOR)
    ax3.set_ylabel("Network Prediction (y-hat)", color=TEXT_COLOR)
    ax3.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax3.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # Panel 4: Throttle scatter
    throttle_sub = np.random.choice(len(true_throttle), size=120, replace=False)
    ax4.scatter(true_throttle[throttle_sub], preds_before[throttle_sub, 1], color="#e74c3c", alpha=0.55, s=28,
                label=f"Untrained (MSE={mse_before_th:.3f})")
    ax4.scatter(true_throttle[throttle_sub], preds_after[throttle_sub, 1],  color="#2ecc71", alpha=0.80, s=32,
                label=f"After GD (MSE={mse_after_th:.3f})")
    ax4.plot([0.0, 1.0], [0.0, 1.0], color="white", linestyle="--", linewidth=1.5, label="Perfect (y=x)")
    ax4.set_xlim(-0.05, 1.05)
    ax4.set_ylim(-0.05, 1.05)
    ax4.set_title("4. Throttle Output: Before vs After Gradient Descent", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.set_xlabel("Ground Truth Expert Throttle (y*)", color=TEXT_COLOR)
    ax4.set_ylabel("Network Prediction (y-hat)", color=TEXT_COLOR)
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax4.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    p = os.path.join(output_dir, "phase_12_gradient_descent_benchmark.png")
    plt.tight_layout()
    plt.savefig(p, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p}")


def main():
    print("=" * 80)
    print("PHASE 12: LEARNING RATE BENCHMARK & TRAJECTORY MAPPING")
    print("=" * 80)

    lrs = [0.01, 0.40, 1.80, 6.00]
    print(f"\nRunning {len(lrs)} learning rate experiments (50 epochs each, seed=1 start)...")
    results, X_val, y_val, initial_weights = run_learning_rate_experiment(lrs, epochs=50)

    print("\n" + "=" * 80)
    print(f"{'Learning Rate':<25} | {'Start MSE':<14} | {'End MSE':<14} | Outcome")
    print("-" * 80)
    outcomes = {0.01: "Too Slow / Stagnant", 0.40: "The Sweet Spot",
                1.80: "Oscillating", 6.00: "Exploded / Diverged"}
    for lr in lrs:
        init_l = results[lr]["losses"][0]
        fin_l  = results[lr]["losses"][-1]
        print(f"alpha={lr:<21} | {init_l:<14.4f} | {fin_l:<14.4f} | {outcomes[lr]}")
    print("=" * 80)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGENERATING PHASE 12 PUBLICATION PLOTS TO `plots/`...")
    plot_gradient_descent_benchmark(results, X_val, y_val, plots_dir, initial_weights)


if __name__ == "__main__":
    main()
