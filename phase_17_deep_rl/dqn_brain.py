"""
Phase 17: Deep Q-Network (DQN) Brain Architecture

Implements the PyTorch Neural Network Function Approximator:
Maps continuous/normalized sensory inputs to 4 discrete action Q-Values:
  s in R^d -> Linear(d, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 4) -> [Q_up, Q_right, Q_down, Q_left]
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class DQNGoatBrain(nn.Module):
    """
    Multi-Layer Perceptron (MLP) Q-Network for the Goat's Brain.
    Replaces tabular lookup notebooks with continuous neural function approximation.
    """

    def __init__(self, state_dim: int = 4, num_actions: int = 4, hidden_dim: int = 64):
        super(DQNGoatBrain, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_actions)

        self._init_weights()

    def _init_weights(self):
        """Kaiming/He normal initialization for stable gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward Pass:
        Input shape: (batch_size, state_dim) or (state_dim,)
        Output shape: (batch_size, num_actions) containing Q(s, a) for all actions.
        """
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        q_values = self.out(h)
        return q_values


def state_to_features(pos: tuple, mdp) -> np.ndarray:
    """
    Converts discrete (row, col) grid coordinates into normalized spatial continuous sensory features:
      1. Normalized Goat Row: r / (rows - 1) in [0, 1]
      2. Normalized Goat Col: c / (cols - 1) in [0, 1]
      3. Tiger Relative Vector: (tiger_r - r) / rows, (tiger_c - c) / cols
      4. Grass Relative Vector: (grass_r - r) / rows, (grass_c - c) / cols
    Total = 6 continuous sensory dimensions!
    """
    r, c = pos
    tr, tc = mdp.tiger_pos
    gr, gc = mdp.grass_pos

    features = np.array([
        r / max(1, mdp.rows - 1),
        c / max(1, mdp.cols - 1),
        (tr - r) / mdp.rows,
        (tc - c) / mdp.cols,
        (gr - r) / mdp.rows,
        (gc - c) / mdp.cols,
    ], dtype=np.float32)

    return features


if __name__ == "__main__":
    brain = DQNGoatBrain(state_dim=6, num_actions=4, hidden_dim=64)
    print(f"DQNGoatBrain Architecture:\n{brain}")
    total_params = sum(p.numel() for p in brain.parameters() if p.requires_grad)
    print(f"Total Trainable Neural Parameters: {total_params}")

    dummy_input = torch.randn(8, 6)
    dummy_q = brain(dummy_input)
    print(f"Sample Batch Forward Pass: Input shape {dummy_input.shape} -> Q-Values shape {dummy_q.shape}")
