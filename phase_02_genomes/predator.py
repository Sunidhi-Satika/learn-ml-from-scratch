import math
import numpy as np


class Predator:
    """
    An active predatory agent that stalks and hunts nearby creatures.
    """

    def __init__(self, position: np.ndarray, speed: float = 2.6, vision_radius: float = 220.0):
        self.position = np.array(position, dtype=np.float64)
        self.speed = speed
        self.vision_radius = vision_radius
        self.heading = np.random.uniform(-math.pi, math.pi)
        self.max_turn = 0.12
        self.kills = 0
        self.target_creature_pos = None

    def hunt(self, living_creature_positions: list[np.ndarray], world_width: int, world_height: int):
        """
        Scans for closest living creature, steers towards it, and updates position.
        """
        self.target_creature_pos = None

        if len(living_creature_positions) > 0:
            diffs = living_creature_positions - self.position
            dists = np.linalg.norm(diffs, axis=1)
            within_sight = np.where(dists <= self.vision_radius)[0]

            if len(within_sight) > 0:
                closest_idx = within_sight[np.argmin(dists[within_sight])]
                self.target_creature_pos = living_creature_positions[closest_idx].copy()
                diff = diffs[closest_idx]

                target_angle = math.atan2(diff[1], diff[0])
                angle_diff = target_angle - self.heading
                while angle_diff > math.pi:
                    angle_diff -= 2 * math.pi
                while angle_diff < -math.pi:
                    angle_diff += 2 * math.pi

                turn = np.clip(angle_diff, -self.max_turn, self.max_turn)
                self.heading += turn

        if self.target_creature_pos is None:
            # Wander gently
            self.heading += np.random.normal(0, 0.05)

        # Keep heading normalized
        if self.heading > math.pi:
            self.heading -= 2 * math.pi
        elif self.heading < -math.pi:
            self.heading += 2 * math.pi

        # Forward movement
        dx = self.speed * math.cos(self.heading)
        dy = self.speed * math.sin(self.heading)
        self.position[0] += dx
        self.position[1] += dy

        # Boundary bounce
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
