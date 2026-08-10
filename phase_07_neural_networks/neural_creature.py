"""
Phase 07: Neural-Brain Driven Autonomous Goat Entity

Wraps sensory perception into an 8D input vector, feeds it through an artificial
neural network (ANN), and actuates steering and throttle.
"""

import math
import numpy as np
from neural_net import NeuralNet


class NeuralCreature:
    """
    An autonomous agent whose actions are dictated by its Neural Network brain.
    """

    def __init__(
        self,
        position: np.ndarray,
        brain: NeuralNet = None,
        name: str = "NeuralGoat",
        initial_energy: float = 100.0,
    ):
        self.position = np.array(position, dtype=np.float64)
        self.brain = brain if brain is not None else NeuralNet()
        self.heading = np.random.uniform(-math.pi, math.pi)
        self.energy = initial_energy
        self.max_energy = 150.0
        self.max_speed = 4.5
        self.max_turn = 0.28
        self.max_vision = 250.0
        self.food_eaten = 0
        self.age = 0
        self.is_alive = True
        self.name = name

        # Sensory state for visual rendering
        self.nearest_food_pos = None
        self.nearest_predator_pos = None
        self.current_obs = np.zeros(8)
        self.current_action = np.zeros(2)

    def sense(
        self,
        food_positions: np.ndarray,
        predator_positions: np.ndarray,
        world_width: int,
        world_height: int,
    ) -> np.ndarray:
        """
        Extracts and normalizes 8 physical sensory signals into [-1.0, 1.0] / [0.0, 1.0].
        """
        if not self.is_alive:
            return np.zeros(8)

        # 1. Sense Food
        food_dist_norm = 1.0
        food_angle_norm = 0.0
        self.nearest_food_pos = None

        if len(food_positions) > 0:
            diffs_f = food_positions - self.position
            dists_f = np.linalg.norm(diffs_f, axis=1)
            within_f = np.where(dists_f <= self.max_vision)[0]

            if len(within_f) > 0:
                closest_f_idx = within_f[np.argmin(dists_f[within_f])]
                food_dist_norm = min(1.0, dists_f[closest_f_idx] / self.max_vision)
                self.nearest_food_pos = food_positions[closest_f_idx].copy()
                food_angle_norm = self._calc_normalized_angle_diff(diffs_f[closest_f_idx])

        # 2. Sense Predator (Tiger)
        pred_dist_norm = 1.0
        pred_angle_norm = 0.0
        self.nearest_predator_pos = None

        if len(predator_positions) > 0:
            diffs_p = predator_positions - self.position
            dists_p = np.linalg.norm(diffs_p, axis=1)
            within_p = np.where(dists_p <= self.max_vision)[0]

            if len(within_p) > 0:
                closest_p_idx = within_p[np.argmin(dists_p[within_p])]
                pred_dist_norm = min(1.0, dists_p[closest_p_idx] / self.max_vision)
                self.nearest_predator_pos = predator_positions[closest_p_idx].copy()
                pred_angle_norm = self._calc_normalized_angle_diff(diffs_p[closest_p_idx])

        # 3. Internal State & Boundaries
        energy_norm = max(0.0, min(1.0, self.energy / self.max_energy))
        wall_x_norm = min(self.position[0], world_width - self.position[0]) / (world_width / 2.0)
        wall_y_norm = min(self.position[1], world_height - self.position[1]) / (world_height / 2.0)
        curr_speed_norm = max(0.0, min(1.0, self.current_action[1]))

        self.current_obs = np.array([
            food_dist_norm,
            food_angle_norm,
            pred_dist_norm,
            pred_angle_norm,
            energy_norm,
            wall_x_norm,
            wall_y_norm,
            curr_speed_norm,
        ], dtype=np.float64)

        return self.current_obs

    def _calc_normalized_angle_diff(self, delta_vec: np.ndarray) -> float:
        """Returns relative target angle offset normalized to [-1.0, 1.0]."""
        target_angle = math.atan2(delta_vec[1], delta_vec[0])
        angle_diff = target_angle - self.heading
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        return float(angle_diff / math.pi)

    def act(self, world_width: int, world_height: int):
        """
        Feeds sensory signals into the Neural Brain and executes motor steering and throttle.
        """
        if not self.is_alive:
            return

        self.age += 1

        # Brain Forward Pass: [Steer (-1..1), Throttle (0..1)]
        self.current_action = self.brain.forward(self.current_obs)
        steer_signal = float(self.current_action[0])
        throttle_signal = float(self.current_action[1])

        # Apply Steering
        self.heading += steer_signal * self.max_turn
        if self.heading > math.pi:
            self.heading -= 2 * math.pi
        elif self.heading < -math.pi:
            self.heading += 2 * math.pi

        # Apply Throttle Speed (1.0 px resting to 4.5 px max)
        speed = 1.0 + throttle_signal * (self.max_speed - 1.0)
        dx = speed * math.cos(self.heading)
        dy = speed * math.sin(self.heading)
        self.position[0] += dx
        self.position[1] += dy

        # Boundary Handling
        margin = 15
        if self.position[0] <= margin:
            self.position[0] = margin
            self.heading = math.pi - self.heading
        elif self.position[0] >= world_width - margin:
            self.position[0] = world_width - margin
            self.heading = math.pi - self.heading

        if self.position[1] <= margin:
            self.position[1] = margin
            self.heading = -self.heading
        elif self.position[1] >= world_height - margin:
            self.position[1] = world_height - margin
            self.heading = -self.heading

        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi

        # Metabolic Energy Burn: resting cost + quadratic kinetic cost
        cost = 0.08 + 0.025 * (speed ** 2)
        self.energy -= cost

        if self.energy <= 0:
            self.energy = 0.0
            self.is_alive = False

    def eat(self, food_energy_gain: float = 40.0):
        self.food_eaten += 1
        self.energy = min(self.max_energy, self.energy + food_energy_gain)

    def kill(self):
        self.energy = 0.0
        self.is_alive = False
