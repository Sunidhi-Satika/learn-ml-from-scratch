"""
Phase 13: Backpropagation Benchmark & 4-Panel Publication Visualizer

Generates publication-quality charts demonstrating:
1. Mathematical Gradient Alignment: Analytical vs Numerical gradients across all 90 parameters.
2. Computation Speedup: Runtime benchmark of Finite Differences vs Vectorized Backpropagation.
3. Deep Convergence Curve: Train & Validation MSE over 300 epochs of Backpropagation.
4. Layer-wise Gradient Flow: Magnitude distribution across W1, b1, W2, b2 ensuring no vanishing gradients.
"""

import os
import sys
import time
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_12_gradient_descent")))

from loss_functions import mse_loss
from expert_dataset import load_expert_dataset
from autograd_engine import BackpropNeuralNet
from gradient_check import compute_numerical_gradient_flat
from train_backprop import train_backprop


def run_benchmarks_and_plot(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    X_train, y_train, X_val, y_val = load_expert_dataset()

    # -------------------------------------------------------------------------
    # 1. Gradient Check Data (Panel 1)
    # -------------------------------------------------------------------------
    np.random.seed(42)
    test_net = BackpropNeuralNet(8, 8, 2)
    sample_idx = np.random.choice(len(X_train), size=64, replace=False)
    X_sample, y_sample = X_train[sample_idx], y_train[sample_idx]

    test_net.forward(X_sample)
    grad_analytical = test_net.get_gradients_flat(y_sample)
    grad_numerical = compute_numerical_gradient_flat(test_net, X_sample, y_sample, eps=1e-6)

    rel_error = np.linalg.norm(grad_analytical - grad_numerical) / (
        np.linalg.norm(grad_analytical) + np.linalg.norm(grad_numerical) + 1e-15
    )

    # -------------------------------------------------------------------------
    # 2. Timing Benchmark (Panel 2): 50 Epochs of Numerical vs Analytical
    # -------------------------------------------------------------------------
    bench_epochs = 40
    bench_batch = 120

    # Numerical runtime (run 10 steps and scale to avoid waiting)
    time_net_num = BackpropNeuralNet(8, 8, 2)
    t0 = time.perf_counter()
    for _ in range(10):
        idx = np.random.choice(len(X_train), size=bench_batch, replace=False)
        _ = compute_numerical_gradient_flat(time_net_num, X_train[idx], y_train[idx], eps=1e-4)
    dt_10_num = time.perf_counter() - t0
    time_num_scaled = (dt_10_num / 10.0) * bench_epochs

    # Analytical runtime (run full 40 epochs)
    time_net_ana = BackpropNeuralNet(8, 8, 2)
    t0 = time.perf_counter()
    for _ in range(bench_epochs):
        idx = np.random.choice(len(X_train), size=bench_batch, replace=False)
        time_net_ana.forward(X_train[idx])
        _ = time_net_ana.backward(y_train[idx])
        time_net_ana.w1 -= 0.1 * _["w1"]
    time_ana = time.perf_counter() - t0
    speedup = time_num_scaled / max(time_ana, 1e-5)

    # -------------------------------------------------------------------------
    # 3. Deep Convergence Data (Panel 3) & Gradient Flow (Panel 4)
    # -------------------------------------------------------------------------
    np.random.seed(1)
    train_net = BackpropNeuralNet(8, 8, 2)
    history = train_backprop(
        model=train_net,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        learning_rate=0.50,
        epochs=300,
        batch_size=250,
        seed=1,
    )

    # Collect layer-wise gradients on full training set
    train_net.forward(X_train)
    final_grads = train_net.backward(y_train)

    grad_w1_mags = np.abs(final_grads["w1"].flatten())
    grad_b1_mags = np.abs(final_grads["b1"].flatten())
    grad_w2_mags = np.abs(final_grads["w2"].flatten())
    grad_b2_mags = np.abs(final_grads["b2"].flatten())

    # -------------------------------------------------------------------------
    # 4. Rendering 4-Panel Publication Figure
    # -------------------------------------------------------------------------
    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG_DARK)

    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(CARD_DARK)
        ax.tick_params(colors=TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d3748")

    # Panel 1: Gradient Alignment Scatter
    ax1.scatter(grad_numerical, grad_analytical, color="#2ecc71", alpha=0.85, s=36, edgecolor="white", linewidth=0.5, label=f"90 Brain Weights (Rel Error = {rel_error:.1e})")
    lims = [
        min(grad_numerical.min(), grad_analytical.min()) - 0.01,
        max(grad_numerical.max(), grad_analytical.max()) + 0.01,
    ]
    ax1.plot(lims, lims, color="white", linestyle="--", linewidth=1.5, label="Perfect Match (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_title("1. Analytical vs Numerical Gradients (All 90 Weights)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Numerical Gradient (Finite Differences)", color=TEXT_COLOR)
    ax1.set_ylabel("Analytical Gradient (Backpropagation)", color=TEXT_COLOR)
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # Panel 2: Computation Speedup Bar Chart
    methods = ["Numerical Finite Diff\n(180 Forward Passes/step)", "Vectorized Backprop\n(1 Forward + 1 Backward)"]
    times = [time_num_scaled * 1000.0, time_ana * 1000.0]  # in milliseconds
    colors = ["#e74c3c", "#2ecc71"]

    bars = ax2.bar(methods, times, color=colors, width=0.45, edgecolor="white", linewidth=0.8)
    ax2.set_ylabel("Execution Time for 40 Epochs (ms)", color=TEXT_COLOR)
    ax2.set_title(f"2. Computation Speedup Benchmark ({speedup:.0f}x Faster!)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")
    for bar, t_val in zip(bars, times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, height + (max(times) * 0.02), f"{t_val:.1f} ms", ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=9)
    ax2.set_ylim(0, max(times) * 1.15)

    # Panel 3: Deep Convergence Curve (300 Epochs)
    epochs_tracked = history["epoch"]
    ax3.plot(epochs_tracked, history["train_mse"], color="#3498db", linewidth=2.0, label="Training MSE")
    ax3.plot(epochs_tracked, history["val_mse"], color="#2ecc71", linewidth=2.4, label="Validation MSE")
    ax3.set_title(f"3. Deep Backprop Convergence: 300 Epochs (Final Val MSE: {history['val_mse'][-1]:.4f})", fontsize=11, fontweight="bold", color="#f8fafc")
    ax3.set_xlabel("Optimization Epoch", color=TEXT_COLOR)
    ax3.set_ylabel("MSE Loss", color=TEXT_COLOR)
    ax3.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax3.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=9)

    # Panel 4: Layer-wise Gradient Flow
    layer_labels = ["W1 (Hidden\n64 weights)", "b1 (Hidden\n8 biases)", "W2 (Output\n16 weights)", "b2 (Output\n2 biases)"]
    layer_data = [grad_w1_mags, grad_b1_mags, grad_w2_mags, grad_b2_mags]
    layer_colors = ["#9b59b6", "#3498db", "#e67e22", "#2ecc71"]

    bplot = ax4.boxplot(
        layer_data,
        tick_labels=layer_labels,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=1.5),
        whiskerprops=dict(color=TEXT_COLOR),
        capprops=dict(color=TEXT_COLOR),
        flierprops=dict(marker="o", color=TEXT_COLOR, alpha=0.5, markersize=3),
    )
    for patch, color in zip(bplot["boxes"], layer_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax4.set_title("4. Layer-wise Gradient Flow (|dL/dθ| Magnitude)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.set_ylabel("Absolute Gradient Magnitude", color=TEXT_COLOR)
    ax4.set_yscale("log")
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")

    out_file = os.path.join(output_dir, "phase_13_backpropagation_benchmark.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\n -> Saved Phase 13 Publication Plot to: {out_file}")


def main():
    print("=" * 80)
    print("PHASE 13: BACKPROPAGATION BENCHMARK & PUBLICATION PLOT GENERATOR")
    print("=" * 80)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    run_benchmarks_and_plot(plots_dir)


if __name__ == "__main__":
    main()
