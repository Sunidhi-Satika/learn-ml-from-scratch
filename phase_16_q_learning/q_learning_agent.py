"""
Phase 16: Model-Free Tabular Q-Learning Agent

Maintains a discrete Q-Table of shape (num_states, num_actions) = (36, 4).
Implements:
1. Epsilon-Greedy Action Selection: Balance exploration (random) and exploitation (greedy).
2. Temporal Difference (TD) Bellman Update:
   Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') * (1 - done) - Q(s, a) ]
"""

import os
import sys
import numpy as np
from typing import Tuple, Optional

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class QLearningAgent:
    """
    Model-Free Tabular Q-Learning Agent for Discrete GridWorld environments.
    """

    def __init__(
        self,
        num_states: int = 36,
        num_actions: int = 4,
        learning_rate: float = 0.15,
        gamma: float = 0.95,
        initial_q_value: float = 0.0,
    ):
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = learning_rate
        self.gamma = gamma

        # Initialize Q-Table (36 States x 4 Actions)
        self.q_table = np.full((num_states, num_actions), initial_q_value, dtype=np.float64)

    def select_action(self, state: int, epsilon: float = 0.10, random_tie_break: bool = True) -> int:
        """
        Epsilon-Greedy Action Selection:
          - With probability epsilon: Explore (choose random action).
          - With probability 1 - epsilon: Exploit (choose action with highest Q-value).
        """
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.num_actions))

        q_row = self.q_table[state]
        if random_tie_break:
            max_val = np.max(q_row)
            best_actions = np.where(q_row == max_val)[0]
            return int(np.random.choice(best_actions))
        else:
            return int(np.argmax(q_row))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """
        Executes one Temporal Difference (TD) Q-Learning update.
        Returns the absolute TD error |delta|.
        """
        current_q = self.q_table[state, action]

        # TD Target: r + gamma * max_a' Q(s', a') * (1 - done)
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        td_error = target - current_q

        # Q-Learning update rule
        self.q_table[state, action] += self.alpha * td_error

        return float(abs(td_error))

    def get_policy(self) -> np.ndarray:
        """Extracts the deterministic greedy policy pi(s) = argmax_a Q(s, a)."""
        return np.argmax(self.q_table, axis=1)

    def get_value_function(self) -> np.ndarray:
        """Computes the state-value function V(s) = max_a Q(s, a)."""
        return np.max(self.q_table, axis=1)

    def save_q_table(self, filepath: str):
        """Saves the Q-table array to a .npy file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, self.q_table)

    def load_q_table(self, filepath: str):
        """Loads a saved Q-table array from a .npy file."""
        self.q_table = np.load(filepath)


if __name__ == "__main__":
    agent = QLearningAgent(num_states=36, num_actions=4)
    print(f"QLearningAgent Initialized with Q-table shape: {agent.q_table.shape}")
    s, a = 0, 1  # State 0, Action RIGHT
    td_err = agent.update(state=s, action=a, reward=40.0, next_state=5, done=True)
    print(f"Sample Update: Q(0, 1) = {agent.q_table[s, a]:.2f} (TD Error: {td_err:.2f})")
