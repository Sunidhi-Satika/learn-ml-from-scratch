import math
import numpy as np
from genome import Genome


class Creature:
    """
    An autonomous creature whose behavior, perception, and metabolism are dictated by its Genome.
    """

    def __init__(
        self,
        position: np.ndarray,
        genome: Genome = None,
        initial_energy: float = 100.0,
        name: str = "Creature",
    ):
        self.position = np.array(position, dtype=np.float64)
        self.genome = genome if genome is not None else Genome()
        self.heading = np.random.uniform(-math.pi, math.pi)
        self.energy = initial_energy
        self.max_energy = 150.0
        self.food_eaten = 0
        self.age = 0
        self.is_alive = True
        self.name = name

        # Sensory state: Food
        self.nearest_food_pos = None
        self.nearest_food_dist = float("inf")
        self.nearest_food_angle_diff = 0.0

        # Sensory state: Predator
        self.nearest_predator_pos = None
        self.nearest_predator_dist = float("inf")
        self.nearest_predator_angle_diff = 0.0

    def sense(self, food_positions: np.ndarray, predator_positions: np.ndarray):
        """
        Scans the environment for nearest food and nearest predator within visual sensory range.
        """
        if not self.is_alive:
            self._clear_sensors()
            return

        vis_radius = self.genome.vision_radius

        # 1. Sense nearest food
        if len(food_positions) > 0:
            diffs_f = food_positions - self.position
            dists_f = np.linalg.norm(diffs_f, axis=1)
            within_sight_f = np.where(dists_f <= vis_radius)[0]

            if len(within_sight_f) > 0:
                closest_f_idx = within_sight_f[np.argmin(dists_f[within_sight_f])]
                self.nearest_food_dist = dists_f[closest_f_idx]
                self.nearest_food_pos = food_positions[closest_f_idx].copy()
                self.nearest_food_angle_diff = self._calc_angle_diff(diffs_f[closest_f_idx])
            else:
                self.nearest_food_pos = None
                self.nearest_food_dist = float("inf")
                self.nearest_food_angle_diff = 0.0
        else:
            self.nearest_food_pos = None
            self.nearest_food_dist = float("inf")
            self.nearest_food_angle_diff = 0.0

        # 2. Sense nearest predator
        if len(predator_positions) > 0:
            diffs_p = predator_positions - self.position
            dists_p = np.linalg.norm(diffs_p, axis=1)
            within_sight_p = np.where(dists_p <= vis_radius)[0]

            if len(within_sight_p) > 0:
                closest_p_idx = within_sight_p[np.argmin(dists_p[within_sight_p])]
                self.nearest_predator_dist = dists_p[closest_p_idx]
                self.nearest_predator_pos = predator_positions[closest_p_idx].copy()
                self.nearest_predator_angle_diff = self._calc_angle_diff(diffs_p[closest_p_idx])
            else:
                self.nearest_predator_pos = None
                self.nearest_predator_dist = float("inf")
                self.nearest_predator_angle_diff = 0.0
        else:
            self.nearest_predator_pos = None
            self.nearest_predator_dist = float("inf")
            self.nearest_predator_angle_diff = 0.0

    def _calc_angle_diff(self, delta_vec: np.ndarray) -> float:
        target_angle = math.atan2(delta_vec[1], delta_vec[0])
        angle_diff = target_angle - self.heading
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi
        return angle_diff

    def _clear_sensors(self):
        self.nearest_food_pos = None
        self.nearest_food_dist = float("inf")
        self.nearest_predator_pos = None
        self.nearest_predator_dist = float("inf")

    def act(self, world_width: int, world_height: int):
        """
        Executes steering (balancing food attraction vs. predator evasion),
        forward motion, boundary physics, and metabolic energy consumption.
        """
        if not self.is_alive:
            return

        self.age += 1
        max_turn = self.genome.max_turn

        # Steering decision: combine predator fear and food attraction
        steering_force = 0.0

        # Evasion has priority if predator is close
        if self.nearest_predator_pos is not None and self.genome.predator_fear > 0:
            # Steer AWAY from predator (opposite angle diff)
            fear_weight = self.genome.predator_fear
            evasion_turn = -fear_weight * self.nearest_predator_angle_diff
            steering_force += evasion_turn * 1.5

        # Food seeking
        if self.nearest_food_pos is not None:
            food_turn = self.genome.food_attraction * self.nearest_food_angle_diff
            steering_force += food_turn

        if self.nearest_food_pos is None and self.nearest_predator_pos is None:
            # Random wandering jitter when nothing is seen
            jitter = np.random.normal(0, max_turn * 0.4)
            steering_force += jitter

        # Apply clamped turn
        turn = np.clip(steering_force, -max_turn, max_turn)
        self.heading += turn

        # Keep heading bounded in [-pi, pi]
        if self.heading > math.pi:
            self.heading -= 2 * math.pi
        elif self.heading < -math.pi:
            self.heading += 2 * math.pi

        # Forward movement
        speed = self.genome.speed
        dx = speed * math.cos(self.heading)
        dy = speed * math.sin(self.heading)
        self.position[0] += dx
        self.position[1] += dy

        # Boundary avoidance / reflection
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

        # Deduct metabolic energy
        cost = self.genome.calculate_energy_cost(speed)
        self.energy -= cost

        if self.energy <= 0:
            self.energy = 0.0
            self.is_alive = False

    def eat(self, food_energy_gain: float = 35.0):
        self.food_eaten += 1
        self.energy = min(self.max_energy, self.energy + food_energy_gain)

    def kill(self):
        """Called when eaten by a predator."""
        self.energy = 0.0
        self.is_alive = False
