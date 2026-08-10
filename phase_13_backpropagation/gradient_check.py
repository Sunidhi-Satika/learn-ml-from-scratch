"""
Phase 13: Mathematical Gradient Checking (Analytical vs Numerical Finite Differences)

Validates the Backpropagation engine by comparing analytical gradients against
central finite differences:
  dL/dw_i ≈ (L(w_i + eps) - L(w_i - eps)) / (2 * eps)

Computes the standard relative difference metric:
  RelError = ||grad_analytical - grad_numerical|| / (||grad_analytical|| + ||grad_numerical||)

Pass criteria: RelError < 1e-7 across multiple random seeds and batch sizes.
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

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))
from loss_functions import mse_loss
from autograd_engine import BackpropNeuralNet


def compute_numerical_gradient_flat(model: BackpropNeuralNet, X: np.ndarray, Y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Computes numerical gradient for all 90 weights using central finite differences."""
    weights = model.get_weights_flat()
    grad_num = np.zeros_like(weights)

    for i in range(len(weights)):
        # +eps
        weights[i] += eps
        model.set_weights_flat(weights)
        preds_plus = model.forward(X)
        loss_plus = mse_loss(preds_plus, Y)

        # -eps
        weights[i] -= 2.0 * eps
        model.set_weights_flat(weights)
        preds_minus = model.forward(X)
        loss_minus = mse_loss(preds_minus, Y)

        # Central difference
        grad_num[i] = (loss_plus - loss_minus) / (2.0 * eps)

        # Restore
        weights[i] += eps

    model.set_weights_flat(weights)
    return grad_num


def run_gradient_check(batch_size: int = 16, seed: int = 42, eps: float = 1e-6, verbose: bool = True) -> float:
    """
    Runs a formal gradient check on a random batch.
    Returns the relative error between analytical and numerical gradients.
    """
    np.random.seed(seed)
    model = BackpropNeuralNet(input_dim=8, hidden_dim=8, output_dim=2)

    # Random synthetic inputs and targets in standard range
    X = np.random.uniform(-1.0, 1.0, size=(batch_size, 8))
    Y = np.zeros((batch_size, 2))
    Y[:, 0] = np.random.uniform(-1.0, 1.0, size=batch_size)  # Steer
    Y[:, 1] = np.random.uniform(0.0, 1.0, size=batch_size)   # Throttle

    # 1. Analytical Gradient via Backprop (The Chain Rule)
    model.forward(X)
    grad_analytical = model.get_gradients_flat(Y)

    # 2. Numerical Gradient via Finite Differences
    grad_numerical = compute_numerical_gradient_flat(model, X, Y, eps=eps)

    # 3. Relative Difference
    numerator = np.linalg.norm(grad_analytical - grad_numerical)
    denominator = np.linalg.norm(grad_analytical) + np.linalg.norm(grad_numerical)
    rel_error = numerator / (denominator + 1e-15)

    if verbose:
        max_abs_diff = np.max(np.abs(grad_analytical - grad_numerical))
        print(f"Seed {seed:02d} | Batch Size {batch_size:02d}:")
        print(f"  ||grad_analytical|| = {np.linalg.norm(grad_analytical):.6f}")
        print(f"  ||grad_numerical||  = {np.linalg.norm(grad_numerical):.6f}")
        print(f"  Max Absolute Diff   = {max_abs_diff:.2e}")
        print(f"  Relative Error      = {rel_error:.2e}  -> {'[PASS] Exact Match!' if rel_error < 1e-7 else '[FAIL]'}")

    return float(rel_error)


def main():
    print("=" * 80)
    print("PHASE 13: MATHEMATICAL GRADIENT CHECK (Backprop vs Finite Differences)")
    print("=" * 80)

    test_configs = [
        {"batch_size": 1, "seed": 42},
        {"batch_size": 8, "seed": 101},
        {"batch_size": 32, "seed": 2024},
        {"batch_size": 128, "seed": 777},
    ]

    all_passed = True
    for cfg in test_configs:
        err = run_gradient_check(batch_size=cfg["batch_size"], seed=cfg["seed"], eps=1e-6, verbose=True)
        if err >= 1e-7:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("RESULT: ALL 4 GRADIENT CHECKS PASSED WITH RELATIVE ERROR < 1e-7!")
        print("The analytical chain rule equations are mathematically flawless.")
    else:
        print("RESULT: Gradient check failed! Please review partial derivatives.")
    print("=" * 80)


if __name__ == "__main__":
    main()
