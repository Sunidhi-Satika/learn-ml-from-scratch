"""
Phase 07: Pure NumPy Neural Network from Scratch

A clean, zero-dependency Multi-Layer Perceptron (ANN) representing the goat's artificial brain.
Maps 8 Sensory Inputs -> 8 Hidden Neurons (ReLU) -> 2 Motor Actions (Tanh & Sigmoid).
Total Tunable Parameters = 90.
"""

import numpy as np
from typing import Tuple


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, z). One-way valve for positive signals."""
    return np.maximum(0.0, z)


def tanh(z: np.ndarray) -> np.ndarray:
    """Hyperbolic Tangent: squashes signal smoothly into [-1.0, 1.0] (Steering)."""
    return np.tanh(z)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid: squashes signal into [0.0, 1.0] (Speed Throttle)."""
    clipped = np.clip(z, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class NeuralNet:
    """
    Feedforward Artificial Neural Network (MLP).
    Input Layer (8) -> Hidden Layer (8, ReLU) -> Output Layer (2, [Tanh, Sigmoid])
    """

    INPUT_LABELS = [
        "Grass Dist (0..1)",
        "Grass Angle (-1..1)",
        "Tiger Dist (0..1)",
        "Tiger Angle (-1..1)",
        "Stomach Energy (0..1)",
        "Wall Dist X (0..1)",
        "Wall Dist Y (0..1)",
        "Current Speed (0..1)",
    ]

    OUTPUT_LABELS = [
        "Steering (-1 L .. +1 R)",
        "Throttle (0 Stop .. 1 Sprint)",
    ]

    def __init__(self, input_dim: int = 8, hidden_dim: int = 8, output_dim: int = 2):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Shapes: W1=(8, 8), b1=(8,), W2=(2, 8), b2=(2,)
        self.w1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)  # He init
        self.b1 = np.zeros(hidden_dim)

        self.w2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)

        # Store latest activations for live visualization
        self.last_inputs = np.zeros(input_dim)
        self.last_hidden_pre = np.zeros(hidden_dim)
        self.last_hidden = np.zeros(hidden_dim)
        self.last_output_pre = np.zeros(output_dim)
        self.last_outputs = np.zeros(output_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Executes one forward pass of thought: Senses (x) -> Hidden -> Actions (y).
        """
        self.last_inputs = np.array(x, dtype=np.float64)

        # 1. Hidden Layer: z1 = W1 * x + b1, h1 = ReLU(z1)
        self.last_hidden_pre = np.dot(self.w1, self.last_inputs) + self.b1
        self.last_hidden = relu(self.last_hidden_pre)

        # 2. Output Layer: z2 = W2 * h1 + b2
        self.last_output_pre = np.dot(self.w2, self.last_hidden) + self.b2

        # 3. Squashing Functions: Steering (Tanh in [-1, 1]), Throttle (Sigmoid in [0, 1])
        steer = tanh(self.last_output_pre[0])
        throttle = sigmoid(self.last_output_pre[1])

        self.last_outputs = np.array([steer, throttle], dtype=np.float64)
        return self.last_outputs

    @property
    def num_parameters(self) -> int:
        """Total number of tunable weight and bias dials (90)."""
        return (self.hidden_dim * self.input_dim) + self.hidden_dim + (self.output_dim * self.hidden_dim) + self.output_dim

    def get_weights_flat(self) -> np.ndarray:
        """Flattens all 90 weights and biases into a 1D genome vector."""
        return np.concatenate([
            self.w1.flatten(),
            self.b1.flatten(),
            self.w2.flatten(),
            self.b2.flatten(),
        ])

    def set_weights_flat(self, vector: np.ndarray):
        """Unpacks a 90-number 1D genome vector back into W1, b1, W2, b2 matrices."""
        vec = np.array(vector, dtype=np.float64).flatten()
        idx = 0

        # W1: (hidden_dim, input_dim) -> (8, 8) = 64
        size_w1 = self.hidden_dim * self.input_dim
        self.w1 = vec[idx : idx + size_w1].reshape((self.hidden_dim, self.input_dim))
        idx += size_w1

        # b1: (hidden_dim,) -> (8,) = 8
        size_b1 = self.hidden_dim
        self.b1 = vec[idx : idx + size_b1].copy()
        idx += size_b1

        # W2: (output_dim, hidden_dim) -> (2, 8) = 16
        size_w2 = self.output_dim * self.hidden_dim
        self.w2 = vec[idx : idx + size_w2].reshape((self.output_dim, self.hidden_dim))
        idx += size_w2

        # b2: (output_dim,) -> (2,) = 2
        size_b2 = self.output_dim
        self.b2 = vec[idx : idx + size_b2].copy()
