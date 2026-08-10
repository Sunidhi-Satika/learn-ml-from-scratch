"""
Phase 13: Backpropagation from Scratch (The Analytical Autograd Engine)

Implements a vectorized 2-layer Neural Network with explicit Forward and Backward passes:
1. Forward Pass: Computes intermediate activations and caches them in memory.
2. Backward Pass: Computes exact analytical gradients for all 90 weights and biases
   simultaneously via the Chain Rule in a single O(1) pass.
"""

import os
import sys
import numpy as np
from typing import Dict, Tuple, Optional

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def relu(z: np.ndarray) -> np.ndarray:
    """ReLU activation: max(0, z)."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU with respect to pre-activation z: 1 if z > 0 else 0."""
    return (z > 0.0).astype(np.float64)


def tanh_activation(z: np.ndarray) -> np.ndarray:
    """Tanh activation: squashes to [-1.0, 1.0]."""
    return np.tanh(z)


def tanh_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of Tanh with respect to pre-activation z, given activation a = tanh(z): 1 - a^2."""
    return 1.0 - (a ** 2)


def sigmoid_activation(z: np.ndarray) -> np.ndarray:
    """Sigmoid activation: squashes to [0.0, 1.0]."""
    clipped = np.clip(z, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
    """Derivative of Sigmoid with respect to pre-activation z, given activation a = sigmoid(z): a * (1 - a)."""
    return a * (1.0 - a)


class BackpropNeuralNet:
    """
    A 2-layer Multi-Layer Perceptron with explicit analytical Backpropagation.
    
    Architecture:
      Input (8) -> Layer 1 (8 Neurons, ReLU) -> Layer 2 (2 Neurons, [Tanh, Sigmoid])
      Total Parameters: 8*8 + 8 + 2*8 + 2 = 90
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 8, output_dim: int = 2):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Layer 1 parameters (He initialization)
        self.w1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)

        # Layer 2 parameters (He initialization)
        self.w2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim, dtype=np.float64)

        # Activation Cache for Backward Pass
        self.cache: Dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Batched Forward Pass.
        
        Args:
            X: Input array of shape (Batch_Size, input_dim) or (input_dim,)
            
        Returns:
            Y_hat: Output array of shape (Batch_Size, output_dim) or (output_dim,)
        """
        single_sample = (X.ndim == 1)
        if single_sample:
            X = X.reshape(1, -1)

        X = np.array(X, dtype=np.float64)

        # 1. Hidden Layer: Z1 = X @ W1^T + b1,  H1 = ReLU(Z1)
        Z1 = X @ self.w1.T + self.b1           # Shape: (B, hidden_dim)
        H1 = relu(Z1)                          # Shape: (B, hidden_dim)

        # 2. Output Layer: Z2 = H1 @ W2^T + b2
        Z2 = H1 @ self.w2.T + self.b2          # Shape: (B, output_dim)

        # 3. Output Activations:
        # Channel 0: Steering (Tanh in [-1, 1])
        # Channel 1: Throttle (Sigmoid in [0, 1])
        Y_hat = np.zeros_like(Z2)
        Y_hat[:, 0] = tanh_activation(Z2[:, 0])
        Y_hat[:, 1] = sigmoid_activation(Z2[:, 1])

        # Cache tensors for the backward pass
        self.cache = {
            "X": X,
            "Z1": Z1,
            "H1": H1,
            "Z2": Z2,
            "Y_hat": Y_hat,
        }

        if single_sample:
            return Y_hat[0]
        return Y_hat

    def backward(self, Y_true: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Batched Backward Pass (The Analytical Chain Rule).
        
        Computes dL/dW1, dL/db1, dL/dW2, dL/db2 for MSE loss:
          L = (1 / (B * K)) * sum((Y_hat - Y_true)^2)
          
        Args:
            Y_true: Target array of shape (Batch_Size, output_dim) or (output_dim,)
            
        Returns:
            grads: Dictionary containing 'w1', 'b1', 'w2', 'b2' gradient matrices.
        """
        if "X" not in self.cache:
            raise RuntimeError("Must call forward() before backward() to populate activation cache.")

        X = self.cache["X"]
        Z1 = self.cache["Z1"]
        H1 = self.cache["H1"]
        Z2 = self.cache["Z2"]
        Y_hat = self.cache["Y_hat"]

        if Y_true.ndim == 1:
            Y_true = Y_true.reshape(1, -1)
        Y_true = np.array(Y_true, dtype=np.float64)

        B = X.shape[0]           # Batch size
        K = self.output_dim      # Output channels (2)
        scale = 2.0 / (B * K)    # Derivative factor for np.mean(diff ** 2)

        # 1. Derivative of MSE Loss wrt Output Predictions: dL/dY_hat
        dY_hat = scale * (Y_hat - Y_true)      # Shape: (B, 2)

        # 2. Local derivatives of Output Activation Functions wrt Z2:
        # Channel 0: d(Tanh)/dZ2 = 1 - Y_hat[:, 0]^2
        # Channel 1: d(Sigmoid)/dZ2 = Y_hat[:, 1] * (1 - Y_hat[:, 1])
        dZ2 = np.zeros_like(Z2)
        dZ2[:, 0] = dY_hat[:, 0] * tanh_derivative(Y_hat[:, 0])
        dZ2[:, 1] = dY_hat[:, 1] * sigmoid_derivative(Y_hat[:, 1])  # Shape: (B, 2)

        # 3. Gradients for Output Layer Parameters:
        # dL/dW2 = dZ2^T @ H1  -> Shape: (2, 8)
        # dL/db2 = sum(dZ2, axis=0) -> Shape: (2,)
        grad_w2 = dZ2.T @ H1
        grad_b2 = np.sum(dZ2, axis=0)

        # 4. Backpropagate error to Hidden Layer:
        # dL/dH1 = dZ2 @ W2 -> Shape: (B, 8)
        dH1 = dZ2 @ self.w2

        # 5. Local derivative of ReLU wrt Z1:
        # dL/dZ1 = dH1 * relu'(Z1) = dH1 * (Z1 > 0)
        dZ1 = dH1 * relu_derivative(Z1)        # Shape: (B, 8)

        # 6. Gradients for Hidden Layer Parameters:
        # dL/dW1 = dZ1^T @ X -> Shape: (8, 8)
        # dL/db1 = sum(dZ1, axis=0) -> Shape: (8,)
        grad_w1 = dZ1.T @ X
        grad_b1 = np.sum(dZ1, axis=0)

        return {
            "w1": grad_w1,
            "b1": grad_b1,
            "w2": grad_w2,
            "b2": grad_b2,
        }

    def get_gradients_flat(self, Y_true: np.ndarray) -> np.ndarray:
        """Runs backward pass and returns a 1D vector of all 90 partial derivatives."""
        grads = self.backward(Y_true)
        return np.concatenate([
            grads["w1"].flatten(),
            grads["b1"].flatten(),
            grads["w2"].flatten(),
            grads["b2"].flatten(),
        ])

    def get_weights_flat(self) -> np.ndarray:
        """Flattens all 90 weights & biases into a 1D vector."""
        return np.concatenate([
            self.w1.flatten(),
            self.b1.flatten(),
            self.w2.flatten(),
            self.b2.flatten(),
        ])

    def set_weights_flat(self, vector: np.ndarray):
        """Unpacks a 90-element 1D vector back into W1, b1, W2, b2 matrices."""
        vec = np.array(vector, dtype=np.float64).flatten()
        idx = 0

        size_w1 = self.hidden_dim * self.input_dim
        self.w1 = vec[idx : idx + size_w1].reshape((self.hidden_dim, self.input_dim))
        idx += size_w1

        size_b1 = self.hidden_dim
        self.b1 = vec[idx : idx + size_b1].copy()
        idx += size_b1

        size_w2 = self.output_dim * self.hidden_dim
        self.w2 = vec[idx : idx + size_w2].reshape((self.output_dim, self.hidden_dim))
        idx += size_w2

        size_b2 = self.output_dim
        self.b2 = vec[idx : idx + size_b2].copy()

    @property
    def num_parameters(self) -> int:
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size
