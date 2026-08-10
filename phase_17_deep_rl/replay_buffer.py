"""
Phase 17: Experience Replay Buffer (The Goat's Hippocampus / Memory Bank)

Stores past survival transitions (state, action, reward, next_state, done).
Enables random mini-batch sampling to break temporal correlation between consecutive steps.
"""

import os
import sys
import random
from typing import Tuple
import numpy as np
import torch

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class ExperienceReplayBuffer:
    """
    Circular FIFO Replay Buffer for Deep Q-Learning.
    Stores transitions in pre-allocated NumPy arrays for maximum memory and speed efficiency.
    """

    def __init__(self, capacity: int = 10000, state_dim: int = 4, device: torch.device = torch.device("cpu")):
        self.capacity = capacity
        self.state_dim = state_dim
        self.device = device

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.idx = 0
        self.size = 0

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Stores a single transition into the circular buffer."""
        self.states[self.idx] = state
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_states[self.idx] = next_state
        self.dones[self.idx] = 1.0 if done else 0.0

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Randomly samples a mini-batch of transitions as PyTorch Tensors.
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        b_states = torch.from_numpy(self.states[indices]).to(self.device)
        b_actions = torch.from_numpy(self.actions[indices]).to(self.device)
        b_rewards = torch.from_numpy(self.rewards[indices]).to(self.device)
        b_next_states = torch.from_numpy(self.next_states[indices]).to(self.device)
        b_dones = torch.from_numpy(self.dones[indices]).to(self.device)

        return b_states, b_actions, b_rewards, b_next_states, b_dones

    def __len__(self) -> int:
        return self.size


if __name__ == "__main__":
    buf = ExperienceReplayBuffer(capacity=100, state_dim=4)
    for i in range(20):
        s = np.random.randn(4).astype(np.float32)
        ns = np.random.randn(4).astype(np.float32)
        buf.push(s, action=i % 4, reward=1.0, next_state=ns, done=(i == 19))
    print(f"Replay Buffer initialized: Current Size = {len(buf)}/100")
    b_s, b_a, b_r, b_ns, b_d = buf.sample(batch_size=8)
    print(f"Sampled Batch Shapes: States {b_s.shape}, Actions {b_a.shape}, Rewards {b_r.shape}")
