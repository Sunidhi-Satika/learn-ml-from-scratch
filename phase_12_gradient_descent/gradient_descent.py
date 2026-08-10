"""
Phase 12: Gradient Descent from Scratch in Pure NumPy

Calculates numerical gradients (finite differences) across the 90 brain parameters
and optimizes the Neural Network using the Gradient Descent update rule:
W = W - alpha * grad(L)
"""

import os
import sys
import numpy as np
from typing import Tuple, List, Dict

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))

from neural_net import NeuralNet
from loss_functions import mse_loss
from expert_dataset import load_expert_dataset


def compute_numerical_gradient(brain: NeuralNet, X: np.ndarray, Y: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Computes the partial derivative dL/dw_i for all 90 weights using central finite differences:
    dL/dw_i ≈ (L(w_i + eps) - L(w_i - eps)) / (2 * eps)
    """
    weights = brain.get_weights_flat()
    grad = np.zeros_like(weights)

    for i in range(len(weights)):
        # 1. Forward nudge (+eps)
        weights[i] += eps
        brain.set_weights_flat(weights)
        preds_plus = np.array([brain.forward(x) for x in X])
        loss_plus = mse_loss(preds_plus, Y)

        # 2. Backward nudge (-eps)
        weights[i] -= 2.0 * eps
        brain.set_weights_flat(weights)
        preds_minus = np.array([brain.forward(x) for x in X])
        loss_minus = mse_loss(preds_minus, Y)

        # 3. Central derivative
        grad[i] = (loss_plus - loss_minus) / (2.0 * eps)

        # 4. Restore original weight
        weights[i] += eps

    brain.set_weights_flat(weights)
    return grad


def train_gradient_descent(
    brain: NeuralNet,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    learning_rate: float = 0.40,
    epochs: int = 60,
    batch_size: int = 250,
) -> Dict[str, list]:
    """
    Trains the neural network using Gradient Descent over the expert dataset.
    """
    history = {"train_loss": [], "val_loss": [], "weights_history": []}

    print(f"Starting Gradient Descent Training: {epochs} Epochs | Learning Rate alpha = {learning_rate}")
    print("-" * 75)

    for epoch in range(epochs):
        # Sample mini-batch for fast gradient computation
        indices = np.random.choice(len(X_train), size=min(batch_size, len(X_train)), replace=False)
        X_batch, y_batch = X_train[indices], y_train[indices]

        # 1. Compute Numerical Gradients: dL/dW
        grad = compute_numerical_gradient(brain, X_batch, y_batch, eps=1e-4)

        # 2. Gradient Descent Update: W = W - alpha * grad
        current_weights = brain.get_weights_flat()
        new_weights = current_weights - learning_rate * grad
        brain.set_weights_flat(new_weights)

        # 3. Evaluate Losses
        train_preds = np.array([brain.forward(x) for x in X_train])
        val_preds = np.array([brain.forward(x) for x in X_val])

        train_loss = mse_loss(train_preds, y_train)
        val_loss = mse_loss(val_preds, y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["weights_history"].append(new_weights.copy())

        if epoch % 10 == 0 or epoch == epochs - 1:
            grad_norm = float(np.linalg.norm(grad))
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f} | ||grad(L)||: {grad_norm:.4f}")

    return history


def main():
    print("=" * 75)
    print("PHASE 12: GRADIENT DESCENT OPTIMIZATION (Calculus Meets Intelligence)")
    print("=" * 75)

    # 1. Load Dataset
    X_train, y_train, X_val, y_val = load_expert_dataset()
    print(f"Loaded Expert Imitation Dataset: {len(X_train)} Train | {len(X_val)} Validation Samples")

    # 2. Initialize Brain
    brain = NeuralNet(input_dim=8, hidden_dim=8, output_dim=2)
    initial_val_preds = np.array([brain.forward(x) for x in X_val])
    initial_loss = mse_loss(initial_val_preds, y_val)
    print(f"Initial Untrained Brain Validation MSE Loss: {initial_loss:.4f}\n")

    # 3. Train via Gradient Descent
    history = train_gradient_descent(
        brain=brain,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        learning_rate=0.40,
        epochs=60,
        batch_size=250,
    )

    final_loss = history["val_loss"][-1]
    improvement = ((initial_loss - final_loss) / initial_loss) * 100.0
    print("\n" + "=" * 75)
    print(f"TRAINING COMPLETE: Final Validation MSE = {final_loss:.4f} ({improvement:.1f}% Loss Reduction!)")
    print("=" * 75)

    # 4. Save Checkpoint
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "calculus_trained_brain.npy"))
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    np.save(checkpoint_path, brain.get_weights_flat())
    print(f" -> Saved Calculus-Trained Brain Checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
