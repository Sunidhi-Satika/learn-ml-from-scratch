"""
Phase 13: High-Performance Vectorized Training via Analytical Backpropagation

Trains the 90-parameter Neural Network on the 2,000-sample Expert Imitation Dataset
using vectorized mini-batch Backpropagation in pure NumPy.
Saves the optimized brain checkpoint to: `checkpoints/backprop_trained_brain.npy`
"""

import os
import sys
import time
import numpy as np
from typing import Dict, List, Tuple

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))
from loss_functions import mse_loss, mae_loss
from expert_dataset import load_expert_dataset
from autograd_engine import BackpropNeuralNet


def train_backprop(
    model: BackpropNeuralNet,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    learning_rate: float = 0.50,
    epochs: int = 300,
    batch_size: int = 250,
    seed: int = 1,
) -> Dict[str, list]:
    """
    Trains the network using vectorized mini-batch Backpropagation.
    """
    rng = np.random.default_rng(seed)
    num_samples = len(X_train)

    history = {
        "epoch": [],
        "train_mse": [],
        "val_mse": [],
        "val_mae": [],
        "val_steer_mse": [],
        "val_throttle_mse": [],
        "grad_norms": [],
        "time_elapsed": [],
    }

    start_time = time.perf_counter()

    for epoch in range(epochs):
        # 1. Mini-batch sampling
        indices = rng.choice(num_samples, size=min(batch_size, num_samples), replace=False)
        X_batch, y_batch = X_train[indices], y_train[indices]

        # 2. Forward & Backward Pass (Vectorized Chain Rule)
        model.forward(X_batch)
        grads = model.backward(y_batch)

        # 3. Gradient Descent Parameter Update: Theta = Theta - alpha * grad
        model.w1 -= learning_rate * grads["w1"]
        model.b1 -= learning_rate * grads["b1"]
        model.w2 -= learning_rate * grads["w2"]
        model.b2 -= learning_rate * grads["b2"]

        # 4. Telemetry Evaluation
        if epoch % 10 == 0 or epoch == epochs - 1:
            preds_train = model.forward(X_train)
            preds_val = model.forward(X_val)

            train_mse = mse_loss(preds_train, y_train)
            val_mse = mse_loss(preds_val, y_val)
            val_mae = mae_loss(preds_val, y_val)
            steer_mse = mse_loss(preds_val[:, 0], y_val[:, 0])
            throttle_mse = mse_loss(preds_val[:, 1], y_val[:, 1])

            flat_grad = np.concatenate([
                grads["w1"].flatten(), grads["b1"].flatten(),
                grads["w2"].flatten(), grads["b2"].flatten(),
            ])
            grad_norm = float(np.linalg.norm(flat_grad))

            history["epoch"].append(epoch)
            history["train_mse"].append(train_mse)
            history["val_mse"].append(val_mse)
            history["val_mae"].append(val_mae)
            history["val_steer_mse"].append(steer_mse)
            history["val_throttle_mse"].append(throttle_mse)
            history["grad_norms"].append(grad_norm)
            history["time_elapsed"].append(time.perf_counter() - start_time)

            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:03d}/{epochs:03d} | Train MSE: {train_mse:.4f} | Val MSE: {val_mse:.4f} | Steer MSE: {steer_mse:.4f} | Throttle MSE: {throttle_mse:.4f}")

    total_time = time.perf_counter() - start_time
    print(f"\nTraining completed in {total_time:.3f} seconds ({epochs / total_time:.1f} epochs/sec)!")
    return history


def main():
    print("=" * 80)
    print("PHASE 13: VECTORIZED BACKPROPAGATION TRAINING PIPELINE")
    print("=" * 80)

    # 1. Load Dataset
    X_train, y_train, X_val, y_val = load_expert_dataset()
    print(f"Loaded Expert Dataset: {len(X_train)} Train | {len(X_val)} Validation Samples\n")

    # 2. Initialize Network (seed=1 for high-loss starting point)
    np.random.seed(1)
    model = BackpropNeuralNet(input_dim=8, hidden_dim=8, output_dim=2)

    initial_preds = model.forward(X_val)
    initial_loss = mse_loss(initial_preds, y_val)
    print(f"Initial Untrained Brain Validation MSE: {initial_loss:.4f}\n")

    # 3. Train via Backpropagation
    history = train_backprop(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        learning_rate=0.50,
        epochs=300,
        batch_size=250,
        seed=1,
    )

    final_loss = history["val_mse"][-1]
    final_steer = history["val_steer_mse"][-1]
    final_throttle = history["val_throttle_mse"][-1]
    reduction = ((initial_loss - final_loss) / initial_loss) * 100.0

    print("\n" + "=" * 80)
    print("FINAL PERFORMANCE SUMMARY:")
    print(f"  Initial Val MSE:      {initial_loss:.4f}")
    print(f"  Final Val MSE:        {final_loss:.4f} ({reduction:.1f}% Loss Reduction!)")
    print(f"  Final Steer MSE:      {final_steer:.4f}")
    print(f"  Final Throttle MSE:   {final_throttle:.4f}")
    print("=" * 80)

    # 4. Save Checkpoint
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "backprop_trained_brain.npy")
    np.save(checkpoint_path, model.get_weights_flat())
    print(f"\n -> Saved Backprop-Trained Brain Checkpoint to:\n    {checkpoint_path}")


if __name__ == "__main__":
    main()
