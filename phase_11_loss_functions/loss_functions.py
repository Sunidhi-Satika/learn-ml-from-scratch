"""
Phase 11: Loss Functions & Error Metrics from Scratch in Pure NumPy

Implements the fundamental mathematical loss functions used in modern Machine Learning:
1. Mean Squared Error (MSE) - Standard regression loss (quadratic penalty)
2. Mean Absolute Error (MAE) - Robust regression loss (linear penalty)
3. Huber Loss - Smooth combination of MSE and MAE
4. Binary Cross-Entropy (BCE) - Universal classification loss (log loss)
"""

import numpy as np
from typing import Union


def mse_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Mean Squared Error: (1/N) * sum((y_pred - y_true)^2)
    Penalizes large errors quadratically; creates smooth parabolic gradients for calculus.
    """
    diff = np.array(y_pred, dtype=np.float64) - np.array(y_true, dtype=np.float64)
    return float(np.mean(diff ** 2))


def mae_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Mean Absolute Error (L1 Loss): (1/N) * sum(|y_pred - y_true|)
    Robust to extreme outliers; linear penalty across all error magnitudes.
    """
    diff = np.abs(np.array(y_pred, dtype=np.float64) - np.array(y_true, dtype=np.float64))
    return float(np.mean(diff))


def huber_loss(y_pred: np.ndarray, y_true: np.ndarray, delta: float = 1.0) -> float:
    """
    Huber Loss: Quadratic for errors <= delta, linear for errors > delta.
    Combines the smooth differentiability of MSE with the outlier robustness of MAE.
    """
    diff = np.abs(np.array(y_pred, dtype=np.float64) - np.array(y_true, dtype=np.float64))
    quadratic = np.minimum(diff, delta)
    linear = diff - quadratic
    loss = 0.5 * (quadratic ** 2) + delta * linear
    return float(np.mean(loss))


def binary_cross_entropy(p_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    """
    Binary Cross-Entropy (Log Loss):
    - (1/N) * sum( y * log(p) + (1 - y) * log(1 - p) )
    The universal classification loss function; measures probabilistic surprise.
    """
    p = np.clip(np.array(p_pred, dtype=np.float64), eps, 1.0 - eps)
    y = np.array(y_true, dtype=np.float64)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.mean(loss))


def run_self_tests():
    """Validates mathematical correctness of all loss functions against analytical truths."""
    print("=" * 70)
    print("RUNNING MATHEMATICAL LOSS FUNCTION UNIT TESTS")
    print("=" * 70)

    # 1. MSE Test: error=2.0 -> loss=4.0
    y_p = np.array([2.0, 0.0])
    y_t = np.array([0.0, 0.0])
    assert np.isclose(mse_loss(y_p, y_t), 2.0), f"MSE expected 2.0, got {mse_loss(y_p, y_t)}"
    assert np.isclose(mse_loss(np.array([3.0]), np.array([1.0])), 4.0)
    assert np.isclose(mse_loss(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0.0)
    print(" [PASS] Mean Squared Error (MSE) verified.")

    # 2. MAE Test: error=2.0 -> loss=2.0
    assert np.isclose(mae_loss(np.array([3.0]), np.array([1.0])), 2.0)
    assert np.isclose(mae_loss(np.array([-5.0]), np.array([0.0])), 5.0)
    print(" [PASS] Mean Absolute Error (MAE) verified.")

    # 3. Huber Loss Test: small error (quadratic) vs large error (linear)
    assert np.isclose(huber_loss(np.array([0.5]), np.array([0.0]), delta=1.0), 0.125)  # 0.5 * 0.5^2
    assert np.isclose(huber_loss(np.array([3.0]), np.array([0.0]), delta=1.0), 2.5)    # 0.5 * 1^2 + 1.0 * (3-1)
    print(" [PASS] Huber Loss (Smooth L1) verified.")

    # 4. Binary Cross-Entropy Test:
    # Perfect confident prediction -> loss ~ 0
    assert binary_cross_entropy(np.array([0.99999]), np.array([1.0])) < 0.001
    # Wrong confident prediction -> high loss
    assert binary_cross_entropy(np.array([0.00001]), np.array([1.0])) > 10.0
    # 50/50 uncertain prediction -> loss = ln(2) ~ 0.6931
    assert np.isclose(binary_cross_entropy(np.array([0.5]), np.array([1.0])), np.log(2.0), atol=1e-4)
    print(" [PASS] Binary Cross-Entropy (Log Loss) verified.")

    print("\nAll mathematical loss functions verified with 100% precision!\n")


if __name__ == "__main__":
    run_self_tests()
