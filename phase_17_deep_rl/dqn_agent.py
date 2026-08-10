"""
Phase 17: Nature Deep Q-Network (DQN) Agent

Integrates:
1. Online Policy Network Q_theta(s)
2. Frozen Target Network Q_theta^-(s)
3. Experience Replay Buffer (Hippocampus Memory Bank)
4. Smooth L1 (Huber) TD Loss + Adam Optimizer + Gradient Clipping
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dqn_brain import DQNGoatBrain
from replay_buffer import ExperienceReplayBuffer


class DQNAgent:
    """
    Nature Deep Q-Network Agent for the continuous-sensory Goat ecosystem.
    """

    def __init__(
        self,
        state_dim: int = 6,
        num_actions: int = 4,
        hidden_dim: int = 64,
        learning_rate: float = 1e-3,
        gamma: float = 0.95,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        use_target_net: bool = True,
        use_replay_buffer: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.use_target_net = use_target_net
        self.use_replay_buffer = use_replay_buffer
        self.device = device

        # 1. Initialize Online Policy Network
        self.policy_net = DQNGoatBrain(state_dim, num_actions, hidden_dim).to(device)

        # 2. Initialize Frozen Target Network
        self.target_net = DQNGoatBrain(state_dim, num_actions, hidden_dim).to(device)
        self.sync_target_net()
        self.target_net.eval()  # Target net is never trained directly

        # 3. Optimizer & Huber Loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()

        # 4. Experience Replay Memory
        self.memory = ExperienceReplayBuffer(capacity=buffer_capacity, state_dim=state_dim, device=device)

    def sync_target_net(self):
        """Copies policy network weights to the frozen target network (theta^- <- theta)."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def select_action(self, state_features: np.ndarray, epsilon: float = 0.05) -> int:
        """
        Epsilon-Greedy Action Selection via Neural Network forward pass.
        """
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.num_actions))

        self.policy_net.eval()
        with torch.no_grad():
            s_tensor = torch.from_numpy(state_features).unsqueeze(0).to(self.device)
            q_values = self.policy_net(s_tensor)
            action = int(q_values.argmax(dim=1).item())
        self.policy_net.train()
        return action

    def store_transition(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Stores experience in memory."""
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[float]:
        """
        Executes one gradient descent step on a mini-batch of replayed memories.
        Returns: Huber Loss value.
        """
        if len(self.memory) < self.batch_size:
            return None

        # Sample mini-batch from hippocampus memory
        b_states, b_actions, b_rewards, b_next_states, b_dones = self.memory.sample(self.batch_size)

        # 1. Current Q-Values: Q_theta(s, a)
        q_pred = self.policy_net(b_states).gather(1, b_actions.unsqueeze(1)).squeeze(1)

        # 2. TD Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            if self.use_target_net:
                next_q = self.target_net(b_next_states).max(dim=1)[0]
            else:
                # Naive DQN: Use policy net directly (causes target chasing)
                next_q = self.policy_net(b_next_states).max(dim=1)[0]

            q_target = b_rewards + self.gamma * next_q * (1.0 - b_dones)

        # 3. Huber Loss Calculation & Backpropagation
        loss = self.loss_fn(q_pred, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients near tiger traps
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        return float(loss.item())

    def save_checkpoint(self, filepath: str):
        """Saves the trained neural brain weights."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.policy_net.state_dict(), filepath)

    def load_checkpoint(self, filepath: str):
        """Loads trained neural brain weights."""
        self.policy_net.load_state_dict(torch.load(filepath, map_location=self.device))
        self.sync_target_net()


if __name__ == "__main__":
    agent = DQNAgent(state_dim=6, num_actions=4, hidden_dim=64)
    print(f"DQNAgent Initialized (TargetNet={agent.use_target_net}, MemoryCapacity={agent.memory.capacity})")
    for i in range(100):
        s = np.random.randn(6).astype(np.float32)
        ns = np.random.randn(6).astype(np.float32)
        agent.store_transition(s, action=i % 4, reward=1.0, next_state=ns, done=(i % 20 == 0))
    loss_val = agent.train_step()
    print(f"Sample Batch Training Step completed! Huber Loss = {loss_val:.4f}")
