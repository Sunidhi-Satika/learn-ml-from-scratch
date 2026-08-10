"""
Phase 14: PyTorch Neural Network Implementation for the Goat Brain

Rebuilds our 8 -> 8 -> 2 artificial neural brain using PyTorch's `torch.nn.Module`.
Features:
- Exact 90-parameter architecture (8 Input -> 8 Hidden ReLU -> 2 Output [Tanh, Sigmoid]).
- Bidirectional parameter conversion between 1D NumPy genome vectors and PyTorch parameters.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class PyTorchGoatNet(nn.Module):
    """
    PyTorch Neural Network representing the Goat Brain.
    
    Architecture:
      - Layer 1 (Hidden): Linear(8 -> 8) + ReLU
      - Layer 2 (Output): Linear(8 -> 2) + Hybrid Output Activation:
          * Channel 0: Tanh (Steering in [-1.0, +1.0])
          * Channel 1: Sigmoid (Throttle in [0.0, 1.0])
          
    Total Parameters: (8*8 + 8) + (2*8 + 2) = 72 + 18 = 90 parameters.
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
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Define layers
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=True)

        # Initialize weights with standard He / Kaiming normal
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward Pass:
          x: Tensor of shape (Batch_Size, 8) or (8,)
          returns: Tensor of shape (Batch_Size, 2) or (2,)
        """
        is_1d = (x.dim() == 1)
        if is_1d:
            x = x.unsqueeze(0)

        # 1. Hidden layer with ReLU: h = max(0, W1 @ x + b1)
        z1 = self.fc1(x)
        h1 = self.relu(z1)

        # 2. Output layer pre-activations: z2 = W2 @ h1 + b2
        z2 = self.fc2(h1)

        # 3. Hybrid Output Head:
        # Channel 0: Steering (Tanh in [-1, +1])
        # Channel 1: Throttle (Sigmoid in [0, 1])
        steer = torch.tanh(z2[:, 0:1])
        throttle = torch.sigmoid(torch.clamp(z2[:, 1:2], min=-15.0, max=15.0))
        y_hat = torch.cat([steer, throttle], dim=1)

        if is_1d:
            return y_hat.squeeze(0)
        return y_hat

    def get_numpy_weights(self) -> np.ndarray:
        """Flattens all 90 PyTorch parameters into a 1D NumPy vector."""
        w1 = self.fc1.weight.detach().cpu().numpy().flatten()
        b1 = self.fc1.bias.detach().cpu().numpy().flatten()
        w2 = self.fc2.weight.detach().cpu().numpy().flatten()
        b2 = self.fc2.bias.detach().cpu().numpy().flatten()
        return np.concatenate([w1, b1, w2, b2]).astype(np.float64)

    def load_numpy_weights(self, vector: np.ndarray):
        """Loads a 1D NumPy parameter vector into PyTorch's trainable parameters."""
        vec = np.array(vector, dtype=np.float64).flatten()
        idx = 0
        target_dtype = self.fc1.weight.dtype

        # W1: shape (8, 8)
        s_w1 = self.hidden_dim * self.input_dim
        w1_data = vec[idx : idx + s_w1].reshape(self.hidden_dim, self.input_dim)
        self.fc1.weight.data = torch.from_numpy(w1_data).to(dtype=target_dtype)
        idx += s_w1

        # b1: shape (8,)
        s_b1 = self.hidden_dim
        b1_data = vec[idx : idx + s_b1]
        self.fc1.bias.data = torch.from_numpy(b1_data).to(dtype=target_dtype)
        idx += s_b1

        # W2: shape (2, 8)
        s_w2 = self.output_dim * self.hidden_dim
        w2_data = vec[idx : idx + s_w2].reshape(self.output_dim, self.hidden_dim)
        self.fc2.weight.data = torch.from_numpy(w2_data).to(dtype=target_dtype)
        idx += s_w2

        # b2: shape (2,)
        s_b2 = self.output_dim
        b2_data = vec[idx : idx + s_b2]
        self.fc2.bias.data = torch.from_numpy(b2_data).to(dtype=target_dtype)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    net = PyTorchGoatNet()
    print(f"PyTorchGoatNet Initialized with {net.num_parameters} tunable parameters.")
    dummy_input = torch.randn(4, 8)
    outputs = net(dummy_input)
    print(f"Batch Forward Pass Shape: {outputs.shape}")
    print(f"Sample Output Actions (Steer in [-1, 1], Throttle in [0, 1]):\n{outputs.detach().numpy()}")
