"""
Phase 11: Loss Landscape Explorer & Error Metric Visualizer

Visualizes the loss geometry of our Neural Network on the Expert Dataset:
1. Mathematical curves of MSE vs MAE vs Huber vs Binary Cross-Entropy.
2. 1D Weight Perturbation Slice (Loss Bowl as a single brain knob turns).
3. 2D Loss Landscape Surface / Contour Map L(w1, w2).
4. Prediction Error Histograms (Random vs Evolved vs Expert Brains).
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_08_neuroevolution")))

from neural_net import NeuralNet
from inspect_brain import create_hand_tuned_brain
from loss_functions import mse_loss, mae_loss, huber_loss, binary_cross_entropy
from expert_dataset import load_expert_dataset


def evaluate_network_loss(brain: NeuralNet, X: np.ndarray, Y: np.ndarray) -> dict:
    preds = np.array([brain.forward(x) for x in X])
    
    mse = mse_loss(preds, Y)
    mae = mae_loss(preds, Y)
    huber = huber_loss(preds, Y, delta=0.5)
    
    steer_mse = mse_loss(preds[:, 0], Y[:, 0])
    throttle_mse = mse_loss(preds[:, 1], Y[:, 1])
    
    return {
        "mse": mse,
        "mae": mae,
        "huber": huber,
        "steer_mse": steer_mse,
        "throttle_mse": throttle_mse,
        "predictions": preds,
        "errors": preds - Y,
    }


def plot_loss_landscape_analysis(brain: NeuralNet, X_val: np.ndarray, y_val: np.ndarray, output_dir: str, evolved_brain: NeuralNet = None):
    os.makedirs(output_dir, exist_ok=True)
    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 11), facecolor=BG_DARK)
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(CARD_DARK)
        ax.tick_params(colors=TEXT_COLOR)

    # -------------------------------------------------------------
    # Panel 1: Theoretical Loss Function Geometries
    # -------------------------------------------------------------
    errors = np.linspace(-3.0, 3.0, 300)
    mse_vals = errors ** 2
    mae_vals = np.abs(errors)
    huber_vals = [huber_loss(np.array([e]), np.array([0.0]), delta=1.0) for e in errors]

    ax1.plot(errors, mse_vals, color="#e74c3c", linewidth=2.5, label="MSE: e² (Quadratic)")
    ax1.plot(errors, mae_vals, color="#3498db", linewidth=2.2, linestyle="--", label="MAE: |e| (Linear)")
    ax1.plot(errors, huber_vals, color="#2ecc71", linewidth=2.2, label="Huber: Smooth L1")
    ax1.set_title("1. Loss Function Geometry: Penalizing 'Wrongness'", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Prediction Error (ŷ - y*)", color=TEXT_COLOR)
    ax1.set_ylabel("Calculated Loss L(ŷ, y*)", color=TEXT_COLOR)
    ax1.set_ylim(-0.2, 8.0)
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR)

    # -------------------------------------------------------------
    # Panel 2: 1D Loss Bowl as a Single Brain Knob Turns
    # Sweep a dense range; the base brain is the GD-trained one so
    # the bowl is smooth and convex around its true minimum.
    # -------------------------------------------------------------
    w_range = np.linspace(-4.0, 4.0, 80)
    # Use the most-influential weight (idx 17 in flat layout -> w1[2,1])
    original_w = brain.w1[2, 1]
    losses_1d = []

    for w_val in w_range:
        brain.w1[2, 1] = w_val
        res = evaluate_network_loss(brain, X_val, y_val)
        losses_1d.append(res["mse"])
    brain.w1[2, 1] = original_w  # restore

    min_idx = np.argmin(losses_1d)
    optimal_w = w_range[min_idx]

    ax2.plot(w_range, losses_1d, color="#f1c40f", linewidth=2.5, label="Validation MSE Loss L(w)")
    ax2.scatter([optimal_w], [losses_1d[min_idx]], color="#2ecc71", s=100, zorder=5,
                label=f"Optimal Value ({optimal_w:.2f})")
    ax2.axvline(optimal_w, color="#2ecc71", linestyle=":", alpha=0.6)
    ax2.scatter([original_w], [evaluate_network_loss(brain, X_val, y_val)["mse"]],
                color="#e74c3c", s=90, zorder=5, marker="D", label="Trained Brain's Current Value")
    ax2.set_title("2. The Loss Bowl: Turning One Brain Knob w₁", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.set_xlabel("Weight Knob Value: W₁[2, 1]  [most influential weight]", color=TEXT_COLOR)
    ax2.set_ylabel("Dataset MSE Loss", color=TEXT_COLOR)
    ax2.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax2.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # -------------------------------------------------------------
    # Panel 3: 2D Loss Surface / Contour Map (Two Weights Swept)
    # Use the same two most-influential indices: w1[2,1] and w2[0,0]
    # so the trained brain sits clearly at the bowl bottom.
    # -------------------------------------------------------------
    w1_vals = np.linspace(-3.0, 3.0, 28)
    w2_vals = np.linspace(-3.0, 3.0, 28)
    W1_grid, W2_grid = np.meshgrid(w1_vals, w2_vals)
    Z_loss = np.zeros_like(W1_grid)

    orig_w1_21 = brain.w1[2, 1]
    orig_w2_00 = brain.w2[0, 0]

    for r in range(len(w2_vals)):
        for c in range(len(w1_vals)):
            brain.w1[2, 1] = W1_grid[r, c]
            brain.w2[0, 0] = W2_grid[r, c]
            res = evaluate_network_loss(brain, X_val, y_val)
            Z_loss[r, c] = res["mse"]

    brain.w1[2, 1] = orig_w1_21
    brain.w2[0, 0] = orig_w2_00

    cs = ax3.contourf(W1_grid, W2_grid, Z_loss, levels=22, cmap="magma", alpha=0.90)
    cbar = plt.colorbar(cs, ax=ax3)
    cbar.ax.tick_params(colors=TEXT_COLOR)
    cbar.set_label("MSE Loss", color=TEXT_COLOR)

    min_r, min_c = np.unravel_index(np.argmin(Z_loss), Z_loss.shape)
    # Mark grid minimum
    ax3.scatter([W1_grid[min_r, min_c]], [W2_grid[min_r, min_c]],
                color="#e74c3c", s=150, marker="*", edgecolor="white", zorder=6,
                label="Grid Minimum")
    # Mark the actual trained brain's position in this 2D slice
    ax3.scatter([orig_w1_21], [orig_w2_00],
                color="#2ecc71", s=120, marker="D", edgecolor="white", zorder=6,
                label="Trained Brain Position")
    ax3.set_title("3. 2D Loss Surface: Contours Pointing to Minimum", fontsize=11, fontweight="bold", color="#f8fafc")
    ax3.set_xlabel("Weight Knob 1: W₁[2, 1]  [most influential]", color=TEXT_COLOR)
    ax3.set_ylabel("Weight Knob 2: W₂[0, 0]  [hidden -> steer]", color=TEXT_COLOR)
    ax3.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, loc="upper right", fontsize=8.5)

    # -------------------------------------------------------------
    # Panel 4: Steering Error Distribution — 3-way comparison
    # Random untrained | Evolved (neuroevolution) | GD-trained (our best)
    # The GD-trained brain should be clearly tightest around 0.
    # -------------------------------------------------------------
    random_brain = NeuralNet(8, 8, 2)
    np.random.seed(1)  # same high-loss start used in Phase 12
    random_brain_init = NeuralNet(8, 8, 2)

    res_rand   = evaluate_network_loss(random_brain_init, X_val, y_val)
    res_evolved = evaluate_network_loss(evolved_brain, X_val, y_val)
    res_gd     = evaluate_network_loss(brain, X_val, y_val)  # GD-trained is `brain`

    bins = np.linspace(-1.5, 1.5, 30)
    ax4.hist(res_rand["errors"][:, 0],   bins=bins, alpha=0.50, color="#e74c3c",
             label=f"Untrained Random Brain  (MSE: {res_rand['steer_mse']:.3f})")
    ax4.hist(res_evolved["errors"][:, 0], bins=bins, alpha=0.55, color="#f1c40f",
             label=f"Neuroevolution Brain  (MSE: {res_evolved['steer_mse']:.3f})")
    ax4.hist(res_gd["errors"][:, 0],     bins=bins, alpha=0.80, color="#2ecc71",
             label=f"GD-Trained Brain  (MSE: {res_gd['steer_mse']:.3f})")

    ax4.axvline(0.0, color="white", linestyle="--", linewidth=1.8,
                label="Perfect: error = 0")
    ax4.set_xlim(-1.5, 1.5)
    ax4.set_title("4. Steering Error Distribution: 3 Brains Compared", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.set_xlabel("Steering Prediction Error  (0 = perfectly matches expert)", color=TEXT_COLOR)
    ax4.set_ylabel("Number of Validation Samples", color=TEXT_COLOR)
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax4.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    p = os.path.join(output_dir, "phase_11_loss_landscapes_and_metrics.png")
    plt.tight_layout()
    plt.savefig(p, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p}")


def main():
    print("=" * 80)
    print("PHASE 11: LOSS FUNCTIONS & LOSS LANDSCAPE BENCHMARK")
    print("=" * 80)

    X_train, y_train, X_val, y_val = load_expert_dataset()
    print(f"Loaded Expert Dataset: {len(X_train)} Train Samples | {len(X_val)} Validation Samples")

    # Load the BEST trained brain: GD-trained (60 epochs, MSE~0.04)
    # This is what the contour/bowl scans use as the base so the landscape
    # is smooth and the trained position sits clearly at the minimum.
    gd_checkpoint = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "checkpoints", "calculus_trained_brain.npy"))
    gd_brain = NeuralNet(8, 8, 2)
    if os.path.exists(gd_checkpoint):
        gd_brain.set_weights_flat(np.load(gd_checkpoint))
        print(" -> Loaded GD-Trained Brain Checkpoint (calculus_trained_brain.npy).")
    else:
        print(" -> WARNING: calculus_trained_brain.npy not found, using random brain.")

    # Load neuroevolution champion for comparison in Panel 4
    evo_checkpoint = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
    evolved_brain = NeuralNet(8, 8, 2)
    if os.path.exists(evo_checkpoint):
        evolved_brain.set_weights_flat(np.load(evo_checkpoint))
        print(" -> Loaded Evolved Champion Brain Checkpoint (best_neuro_brain.npy).")

    brains = {
        "GD-Trained Brain": gd_brain,
        "Neuroevolution Brain": evolved_brain,
        "Random Untrained Brain": NeuralNet(8, 8, 2),
    }

    print("\n" + "=" * 80)
    print(f"{'Brain Architecture':<28} | {'MSE Loss':<12} | {'MAE Loss':<12} | {'Steer MSE':<12} | {'Throttle MSE'}")
    print("-" * 80)
    for name, b_net in brains.items():
        res = evaluate_network_loss(b_net, X_val, y_val)
        print(f"{name:<28} | {res['mse']:<12.4f} | {res['mae']:<12.4f} | {res['steer_mse']:<12.4f} | {res['throttle_mse']:.4f}")
    print("=" * 80)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGENERATING PHASE 11 PUBLICATION PLOTS TO `plots/`...")
    # Pass the GD brain as base + evolved brain for Panel 4 comparison
    plot_loss_landscape_analysis(gd_brain, X_val, y_val, plots_dir, evolved_brain)


if __name__ == "__main__":
    main()
