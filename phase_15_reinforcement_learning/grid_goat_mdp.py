"""
Phase 15: Discrete GridWorld Markov Decision Process (MDP) for the Goat World

Formalizes the 5-Tuple MDP: <S, A, P, R, gamma>
- States S: Discrete 2D coordinates (r, c) on a 6x6 grid.
- Actions A: {0: UP, 1: RIGHT, 2: DOWN, 3: LEFT}
- Transitions P(s' | s, a): 80% intended direction, 10% left slip, 10% right slip.
- Rewards R(s, a, s'): +40.0 at Grass, -50.0 at Tiger, -0.2 step energy cost.
- Terminal States: Grass (Goal) and Tiger (Predator Danger).
"""

import os
import sys
import numpy as np
from typing import Dict, List, Tuple

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


class GridGoatMDP:
    """
    Discrete GridWorld Markov Decision Process representing the Goat, Grass, and Tiger ecosystem.
    
    Grid Layout (6x6):
      (0,0) Start Goat   .       .       .       .       .
        .                .       .       .       .       .
        .                .    🐅 Tiger   .       .       .   (2,2)
        .                .       .       .       .       .
        .                .       .       .       .       .
        .                .       .       .       .    🌿 Grass (5,5)
    """

    ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]
    ACTION_SYMBOLS = ["↑", "→", "↓", "←"]
    ACTION_DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # (row_change, col_change)

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    def __init__(
        self,
        grid_rows: int = 6,
        grid_cols: int = 6,
        grass_pos: Tuple[int, int] = (5, 5),
        tiger_pos: Tuple[int, int] = (2, 2),
        obstacles: List[Tuple[int, int]] = None,
        slip_prob: float = 0.10,
        step_cost: float = -0.20,
        grass_reward: float = 40.0,
        tiger_penalty: float = -50.0,
    ):
        self.rows = grid_rows
        self.cols = grid_cols
        self.grass_pos = grass_pos
        self.tiger_pos = tiger_pos
        self.obstacles = obstacles or [(2, 3), (3, 2)]  # Boulders blocking paths
        self.slip_prob = slip_prob
        self.step_cost = step_cost
        self.grass_reward = grass_reward
        self.tiger_penalty = tiger_penalty

        self.num_states = self.rows * self.cols
        self.num_actions = 4

    def pos_to_state(self, pos: Tuple[int, int]) -> int:
        """Maps (row, col) coordinate to 1D state index."""
        r, c = pos
        return r * self.cols + c

    def state_to_pos(self, state: int) -> Tuple[int, int]:
        """Maps 1D state index to (row, col) coordinate."""
        return (state // self.cols, state % self.cols)

    def is_terminal(self, state: int) -> bool:
        """Terminal states end the episode (Grass reached or Tiger caught)."""
        pos = self.state_to_pos(state)
        return (pos == self.grass_pos) or (pos == self.tiger_pos)

    def is_obstacle(self, pos: Tuple[int, int]) -> bool:
        """Returns True if position is a wall or boulder."""
        return pos in self.obstacles

    def get_transitions(self, state: int, action: int) -> List[Tuple[float, int, float, bool]]:
        """
        Returns all possible transition outcomes for (state, action):
          List of (probability, next_state, reward, is_terminal)
        """
        if self.is_terminal(state):
            # Terminal states loop to themselves with zero reward
            return [(1.0, state, 0.0, True)]

        r, c = self.state_to_pos(state)
        outcomes = []

        # Action slip dynamics: Intended (1 - 2*slip), Left slip, Right slip
        intended_action = action
        left_slip_action = (action - 1) % 4
        right_slip_action = (action + 1) % 4

        action_chances = [
            (intended_action, 1.0 - 2.0 * self.slip_prob),
            (left_slip_action, self.slip_prob),
            (right_slip_action, self.slip_prob),
        ]

        for act, prob in action_chances:
            if prob <= 0.0:
                continue

            dr, dc = self.ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc

            # Boundary bouncing & Obstacle collision check
            if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols or self.is_obstacle((nr, nc)):
                next_pos = (r, c)  # Bump and stay in place
            else:
                next_pos = (nr, nc)

            next_state = self.pos_to_state(next_pos)

            # Determine reward
            if next_pos == self.grass_pos:
                reward = self.grass_reward + self.step_cost
                term = True
            elif next_pos == self.tiger_pos:
                reward = self.tiger_penalty + self.step_cost
                term = True
            else:
                reward = self.step_cost
                term = False

            outcomes.append((prob, next_state, reward, term))

        return outcomes


if __name__ == "__main__":
    mdp = GridGoatMDP()
    print(f"GridGoatMDP Initialized: {mdp.rows}x{mdp.cols} Grid ({mdp.num_states} states, {mdp.num_actions} actions)")
    print(f"  Grass Pos: {mdp.grass_pos} (Reward: {mdp.grass_reward})")
    print(f"  Tiger Pos: {mdp.tiger_pos} (Penalty: {mdp.tiger_penalty})")
    print(f"  Obstacles: {mdp.obstacles}")

    s0 = mdp.pos_to_state((0, 0))
    transitions = mdp.get_transitions(s0, GridGoatMDP.RIGHT)
    print(f"\nSample Transitions from (0,0) moving RIGHT:")
    for prob, ns, rew, term in transitions:
        print(f"  P={prob:.2f} -> Next Pos: {mdp.state_to_pos(ns)} | Reward: {rew:+.2f} | Terminal: {term}")
