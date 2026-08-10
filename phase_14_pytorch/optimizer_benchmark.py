"""
Phase 14: Optimizer Benchmark & 4-Panel Publication Visualizer

Compares 4 modern optimization algorithms in PyTorch:
1. Vanilla SGD (Stochastic Gradient Descent)
2. SGD + Momentum (Nesterov/Polyak heavy ball)
3. RMSprop (Root Mean Square Propagation - Geoff Hinton)
4. Adam (Adaptive Moment Estimation - Kingma & Ba 2014) 🥇

Generates publication-quality figure: `plots/phase_14_pytorch_benchmark.png`
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_13_backpropagation")))

from expert_dataset import load_expert_dataset
from autograd_engine import BackpropNeuralNet
from pytorch_goat_net import PyTorchGoatNet
from train_pytorch import GoatExpertDataset, evaluate_model
from autograd_equivalence_test import extract_pytorch_gradients_flat


def run_optimizer_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 250,
) -> dict:
    """Trains 4 identical PyTorch models using different optimizers from the same initial weights."""
    train_dataset = GoatExpertDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=250, shuffle=True)

    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).float()

    # Fixed starting weights across all 4 optimizers (Standard He/Kaiming init)
    torch.manual_seed(1)
    np.random.seed(1)
    base_net = PyTorchGoatNet()
    init_weights = base_net.get_numpy_weights()

    configs = {
        "Vanilla SGD": {
            "opt_fn": lambda params: torch.optim.SGD(params, lr=0.25),
            "color": "#e74c3c",
            "desc": "alpha=0.25 (No momentum)",
        },
        "SGD + Momentum": {
            "opt_fn": lambda params: torch.optim.SGD(params, lr=0.15, momentum=0.9),
            "color": "#f1c40f",
            "desc": "alpha=0.15, beta=0.9 (Heavy Ball)",
        },
        "RMSprop": {
            "opt_fn": lambda params: torch.optim.RMSprop(params, lr=0.003, alpha=0.99),
            "color": "#3498db",
            "desc": "alpha=0.003 (Adaptive scale)",
        },
        "Adam": {
            "opt_fn": lambda params: torch.optim.Adam(params, lr=0.01, betas=(0.9, 0.999)),
            "color": "#2ecc71",
            "desc": "alpha=0.01 (Momentum + Scale) [Optimal]",
        },
    }

    criterion = nn.MSELoss()
    results = {}

    for name, cfg in configs.items():
        model = PyTorchGoatNet()
        model.load_numpy_weights(init_weights)
        optimizer = cfg["opt_fn"](model.parameters())

        losses = []
        t0 = time.perf_counter()

        for epoch in range(epochs):
            model.train()
            for bx, by in train_loader:
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

            # Record validation loss
            eval_metrics = evaluate_model(model, X_val_t, y_val_t)
            losses.append(eval_metrics["val_mse"])

        dt = time.perf_counter() - t0
        results[name] = {
            "losses": losses,
            "final_mse": losses[-1],
            "time": dt,
            "color": cfg["color"],
            "desc": cfg["desc"],
            "model": model,
            "optimizer": optimizer,
        }
        print(f"  {name:<16}: Start Val MSE={losses[0]:.4f} -> Final Val MSE={losses[-1]:.4f} ({dt:.2f}s)")

    return results


def plot_pytorch_benchmark(results: dict, X_train: np.ndarray, y_train: np.ndarray, output_dir: str):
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

    # -------------------------------------------------------------------------
    # Panel 1: PyTorch Autograd vs Scratch Backprop Equivalence Scatter
    # -------------------------------------------------------------------------
    np.random.seed(42)
    sample_w = np.random.randn(90) * 0.4
    scratch_net = BackpropNeuralNet(8, 8, 2)
    scratch_net.set_weights_flat(sample_w)

    torch_net = PyTorchGoatNet().double()
    torch_net.load_numpy_weights(sample_w)

    sample_x = X_train[:64]
    sample_y = y_train[:64]
    scratch_net.forward(sample_x)
    scratch_grads = scratch_net.get_gradients_flat(sample_y)

    torch_net.zero_grad()
    t_out = torch_net(torch.from_numpy(sample_x).double())
    t_loss = nn.MSELoss()(t_out, torch.from_numpy(sample_y).double())
    t_loss.backward()
    torch_grads = extract_pytorch_gradients_flat(torch_net)

    rel_diff = np.linalg.norm(torch_grads - scratch_grads) / (
        np.linalg.norm(torch_grads) + np.linalg.norm(scratch_grads) + 1e-15
    )

    ax1.scatter(scratch_grads, torch_grads, color="#2ecc71", alpha=0.85, s=36, edgecolor="white", linewidth=0.5, label=f"90 Parameter Gradients\n(Rel Error = {rel_diff:.1e})")
    lims = [
        min(scratch_grads.min(), torch_grads.min()) - 0.01,
        max(scratch_grads.max(), torch_grads.max()) + 0.01,
    ]
    ax1.plot(lims, lims, color="white", linestyle="--", linewidth=1.5, label="Perfect Match (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_title("1. PyTorch Autograd vs Scratch NumPy Gradients", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Phase 13 Scratch Gradient (dL/dw)", color=TEXT_COLOR)
    ax1.set_ylabel("Phase 14 PyTorch Autograd Gradient (tensor.grad)", color=TEXT_COLOR)
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 2: Modern Optimizer Convergence Battle
    # -------------------------------------------------------------------------
    epochs_range = range(len(list(results.values())[0]["losses"]))
    for name, data in results.items():
        lw = 2.6 if name == "Adam" else 1.8
        ax2.plot(epochs_range, data["losses"], color=data["color"], linewidth=lw, label=f"{name}: {data['desc']}")

    ax2.set_title("2. Modern Optimizer Convergence Comparison (250 Epochs)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax2.set_xlabel("Training Epoch", color=TEXT_COLOR)
    ax2.set_ylabel("Validation MSE Loss", color=TEXT_COLOR)
    ax2.set_ylim(0.0, 0.12)
    ax2.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax2.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel 3: Adam Internal State (Momentum m_t vs Velocity sqrt(v_t))
    # -------------------------------------------------------------------------
    adam_opt = results["Adam"]["optimizer"]
    m_list = []
    v_list = []
    for p in results["Adam"]["model"].parameters():
        state = adam_opt.state[p]
        if "exp_avg" in state:
            m_list.extend(state["exp_avg"].cpu().numpy().flatten())
            v_list.extend(np.sqrt(state["exp_avg_sq"].cpu().numpy().flatten()))

    if len(m_list) > 0:
        m_arr = np.array(m_list)
        v_arr = np.array(v_list)
        effective_step = np.abs(m_arr) / (v_arr + 1e-8)
        scatter = ax3.scatter(v_arr, np.abs(m_arr), c=effective_step, cmap="plasma", alpha=0.85, s=40, edgecolor="white", linewidth=0.4)
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.ax.tick_params(colors=TEXT_COLOR)
        cbar.set_label("Effective Normalized Step (|m| / √v)", color=TEXT_COLOR)
        ax3.set_xlabel("2nd Moment: Gradient Velocity (√v_t)", color=TEXT_COLOR)
        ax3.set_ylabel("1st Moment: Gradient Momentum (|m_t|)", color=TEXT_COLOR)
        ax3.set_title("3. Adam Adaptive Step Dynamics (|m_t| vs √v_t across 90 dials)", fontsize=11, fontweight="bold", color="#f8fafc")
        ax3.grid(True, linestyle="--", alpha=0.4, color="#2d3748")

    # -------------------------------------------------------------------------
    # Panel 4: Final Validation MSE Leaderboard
    # -------------------------------------------------------------------------
    names = list(results.keys())
    final_mses = [results[n]["final_mse"] for n in names]
    bar_colors = [results[n]["color"] for n in names]

    bars = ax4.bar(names, final_mses, color=bar_colors, width=0.5, edgecolor="white", linewidth=0.8)
    ax4.set_ylabel("Final Validation MSE Loss", color=TEXT_COLOR)
    ax4.set_title("4. Final Optimization Leaderboard (Lowest Loss Wins)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax4.grid(True, linestyle="--", alpha=0.4, color="#2d3748", axis="y")

    for bar, mse_val in zip(bars, final_mses):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2.0, height + 0.001, f"{mse_val:.4f}", ha="center", va="bottom", color=TEXT_COLOR, fontweight="bold", fontsize=9)
    ax4.set_ylim(0, max(final_mses) * 1.25)

    out_path = os.path.join(output_dir, "phase_14_pytorch_benchmark.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\n -> Saved Phase 14 Publication Plot to:\n    {out_path}")


def main():
    print("=" * 80)
    print("PHASE 14: PYTORCH OPTIMIZER BENCHMARK & PUBLICATION PLOT GENERATOR")
    print("=" * 80)

    X_train, y_train, X_val, y_val = load_expert_dataset()
    print(f"Loaded Expert Dataset: {len(X_train)} Train | {len(X_val)} Validation Samples\n")

    print("Running 4 Optimizer Experiments (250 Epochs each)...")
    results = run_optimizer_comparison(X_train, y_train, X_val, y_val, epochs=250)

    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGenerating Phase 14 Publication Plot...")
    plot_pytorch_benchmark(results, X_train, y_train, plots_dir)


if __name__ == "__main__":
    main()
