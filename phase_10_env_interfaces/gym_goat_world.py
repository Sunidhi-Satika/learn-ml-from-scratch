"""
Phase 10: Standardized Gymnasium Environment for Tiger-Goat-Grass World

Implements the universal 5-tuple reinforcement learning interface:
obs, reward, terminated, truncated, info = env.step(action)
"""

import math
import warnings
from typing import Tuple, Dict, Any, Optional, Union
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame


class BoxSpace:
    """Lightweight standalone Box space (min/max continuous bounds)."""

    def __init__(self, low: Union[float, np.ndarray], high: Union[float, np.ndarray], shape: Tuple[int, ...], dtype=np.float32):
        self.shape = shape
        self.dtype = dtype
        self.low = np.full(shape, low, dtype=dtype) if np.isscalar(low) else np.array(low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype) if np.isscalar(high) else np.array(high, dtype=dtype)

    def sample(self) -> np.ndarray:
        return np.random.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, x: np.ndarray) -> bool:
        return bool(np.all(x >= self.low) and np.all(x <= self.high))


class DiscreteSpace:
    """Lightweight standalone Discrete space (0 to n-1 choices)."""

    def __init__(self, n: int):
        self.n = n

    def sample(self) -> int:
        return int(np.random.randint(0, self.n))

    def contains(self, x: int) -> bool:
        return 0 <= int(x) < self.n


class GoatWorldEnv:
    """
    Standard Gymnasium Environment for the Autonomous Goat Simulation.

    Observation Space: Box(8,)
        [0] Distance to nearest grass (0.0 to 1.0)
        [1] Relative angle to nearest grass (-1.0 to +1.0)
        [2] Distance to nearest tiger (0.0 to 1.0)
        [3] Relative angle to nearest tiger (-1.0 to +1.0)
        [4] Stomach Energy (0.0 to 1.0)
        [5] Horizontal Wall Proximity (0.0 to 1.0)
        [6] Vertical Wall Proximity (0.0 to 1.0)
        [7] Current Speed (0.0 to 1.0)

    Action Space: Box(2,) (Continuous)
        [0] Steering Torque (-1.0 Full Left to +1.0 Full Right)
        [1] Speed Throttle (0.0 Rest/Brake to 1.0 Sprint)

    Discrete Action Space (Alternative): Discrete(5)
        0: Turn Left  [-1.0, 0.5]
        1: Turn Right [+1.0, 0.5]
        2: Straight   [ 0.0, 0.6]
        3: Sprint     [ 0.0, 1.0]
        4: Brake      [ 0.0, 0.1]
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    DISCRETE_ACTION_MAP = {
        0: np.array([-1.0, 0.5], dtype=np.float32),  # Turn Left
        1: np.array([1.0, 0.5], dtype=np.float32),   # Turn Right
        2: np.array([0.0, 0.6], dtype=np.float32),   # Straight
        3: np.array([0.0, 1.0], dtype=np.float32),   # Sprint
        4: np.array([0.0, 0.1], dtype=np.float32),   # Brake
    }

    def __init__(
        self,
        width: int = 850,
        height: int = 700,
        num_food: int = 50,
        num_predators: int = 2,
        predator_speed: float = 2.4,
        max_episode_steps: int = 500,
        render_mode: Optional[str] = None,
    ):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.predator_speed = predator_speed
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        # Define Standard Spaces
        self.observation_space = BoxSpace(
            low=np.array([0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            shape=(8,),
            dtype=np.float32,
        )

        self.action_space = BoxSpace(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )

        self.discrete_action_space = DiscreteSpace(n=5)

        # Pygame Rendering Attributes
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None

        # Internal State
        self.goat_pos = np.zeros(2, dtype=np.float64)
        self.goat_heading = 0.0
        self.goat_energy = 100.0
        self.max_energy = 150.0
        self.food_eaten = 0
        self.current_step = 0
        self.max_vision = 220.0
        self.food_positions = np.zeros((num_food, 2), dtype=np.float64)
        self.predators = []

        self.last_action = np.zeros(2, dtype=np.float32)
        self.nearest_food_pos = None
        self.nearest_pred_pos = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets environment to an initial state and returns (obs, info)."""
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0
        self.food_eaten = 0
        self.goat_energy = 100.0
        self.goat_pos = np.array([self.width / 2.0, self.height / 2.0], dtype=np.float64)
        self.goat_heading = float(np.random.uniform(-np.pi, np.pi))

        # Spawn Food
        self.food_positions = np.random.uniform(
            [40, 50], [self.width - 40, self.height - 40], size=(self.num_food, 2)
        ).astype(np.float64)

        # Spawn Predators (Tigers with Safe Distance Guarantee - No Spawn Killing)
        self.predators = []
        min_safe_dist = 220.0  # Buffer radius ensuring goat has time to perceive & react
        for _ in range(self.num_predators):
            p_pos = None
            for _attempt in range(100):
                candidate_pos = np.random.uniform([50, 50], [self.width - 50, self.height - 50])
                if np.linalg.norm(candidate_pos - self.goat_pos) >= min_safe_dist:
                    p_pos = candidate_pos
                    break
            if p_pos is None:
                # Fallback: place in opposite corner
                p_pos = np.array([50.0, 50.0]) if self.goat_pos[0] > self.width / 2.0 else np.array([self.width - 50.0, self.height - 50.0])

            self.predators.append({
                "pos": p_pos.astype(np.float64),
                "heading": float(np.random.uniform(-np.pi, np.pi)),
                "speed": self.predator_speed,
                "vision": 220.0,
            })

        # Reset Metrics & Territory Grid (10x10 sectors)
        self.grid_visited = set()
        self.tiger_dodges = 0
        gx_cell = int(np.clip(self.goat_pos[0] / (self.width / 10.0), 0, 9))
        gy_cell = int(np.clip(self.goat_pos[1] / (self.height / 10.0), 0, 9))
        self.grid_visited.add((gx_cell, gy_cell))

        obs = self._get_obs()
        info = {
            "food_eaten": 0,
            "energy": self.goat_energy,
            "step": 0,
            "lifespan_fraction": 0.0,
            "territory_coverage": 1.0,
            "tiger_dodges": 0,
            "qol_score": 0.0,
        }
        return obs, info

    def step(self, action: Union[np.ndarray, int, list]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Executes one environment step.
        Returns: (obs, reward, terminated, truncated, info)
        """
        self.current_step += 1

        # 1. Action Translation
        if isinstance(action, (int, np.integer)):
            act_vec = self.DISCRETE_ACTION_MAP.get(int(action), np.array([0.0, 0.5], dtype=np.float32))
        else:
            act_vec = np.clip(np.array(action, dtype=np.float32), self.action_space.low, self.action_space.high)

        self.last_action = act_vec.copy()
        steer = float(act_vec[0])
        throttle = float(act_vec[1])

        # 2. Apply Goat Kinematics
        max_turn = 0.28
        self.goat_heading += steer * max_turn
        while self.goat_heading > np.pi: self.goat_heading -= 2 * np.pi
        while self.goat_heading < -np.pi: self.goat_heading += 2 * np.pi

        speed = 1.0 + throttle * 3.5  # 1.0 px to 4.5 px
        dx = speed * math.cos(self.goat_heading)
        dy = speed * math.sin(self.goat_heading)
        self.goat_pos[0] += dx
        self.goat_pos[1] += dy

        # Boundary Handling
        margin = 15
        if self.goat_pos[0] <= margin:
            self.goat_pos[0] = margin
            self.goat_heading = np.pi - self.goat_heading
        elif self.goat_pos[0] >= self.width - margin:
            self.goat_pos[0] = self.width - margin
            self.goat_heading = np.pi - self.goat_heading

        if self.goat_pos[1] <= margin:
            self.goat_pos[1] = margin
            self.goat_heading = -self.goat_heading
        elif self.goat_pos[1] >= self.height - margin:
            self.goat_pos[1] = self.height - margin
            self.goat_heading = -self.goat_heading

        # Territory Grid Tracking
        gx_cell = int(np.clip(self.goat_pos[0] / (self.width / 10.0), 0, 9))
        gy_cell = int(np.clip(self.goat_pos[1] / (self.height / 10.0), 0, 9))
        self.grid_visited.add((gx_cell, gy_cell))

        # Energy Burn
        cost = 0.08 + 0.025 * (speed ** 2)
        self.goat_energy -= cost

        # 3. Move Predators (Tigers)
        died_by_tiger = False
        prev_min_p_dist = 999.0
        for p in self.predators:
            diff = self.goat_pos - p["pos"]
            dist = np.linalg.norm(diff)
            prev_min_p_dist = min(prev_min_p_dist, dist)

            if dist <= p["vision"]:
                target_a = math.atan2(diff[1], diff[0])
                diff_a = target_a - p["heading"]
                while diff_a > np.pi: diff_a -= 2 * np.pi
                while diff_a < -np.pi: diff_a += 2 * np.pi
                p["heading"] += max(-0.14, min(0.14, diff_a))

            p["pos"][0] += p["speed"] * math.cos(p["heading"])
            p["pos"][1] += p["speed"] * math.sin(p["heading"])

            # Bounce
            if p["pos"][0] <= 15 or p["pos"][0] >= self.width - 15: p["heading"] = np.pi - p["heading"]
            if p["pos"][1] <= 15 or p["pos"][1] >= self.height - 15: p["heading"] = -p["heading"]

            if np.linalg.norm(p["pos"] - self.goat_pos) <= 16.0:
                died_by_tiger = True

        # Track Close Evasions (Dodges)
        new_min_p_dist = min(np.linalg.norm(p["pos"] - self.goat_pos) for p in self.predators)
        if prev_min_p_dist < 150.0 and new_min_p_dist > prev_min_p_dist:
            self.tiger_dodges += 1

        # 4. Check Food Eating
        reward = 0.10  # Active life baseline
        dists_f = np.linalg.norm(self.food_positions - self.goat_pos, axis=1)
        eaten_indices = np.where(dists_f <= 12.0)[0]
        for f_idx in eaten_indices:
            self.food_eaten += 1
            self.goat_energy = min(self.max_energy, self.goat_energy + 40.0)
            reward += 40.0  # Big reward for nutrition!
            self.food_positions[f_idx] = np.random.uniform(
                [40, 50], [self.width - 40, self.height - 40]
            )

        # 5. Alignment Reward
        obs = self._get_obs()
        if self.nearest_food_pos is not None:
            reward += (1.0 - abs(obs[1])) * 0.08

        # 6. Termination / Truncation Check
        terminated = False
        if died_by_tiger:
            terminated = True
            reward -= 100.0  # Tiger death penalty
            self.goat_energy = 0.0
        elif self.goat_energy <= 0.0:
            terminated = True
            reward -= 50.0  # Starvation penalty
            self.goat_energy = 0.0

        truncated = (self.current_step >= self.max_episode_steps)

        lifespan_fraction = float(self.current_step / self.max_episode_steps)
        territory_cov = float(len(self.grid_visited) / 100.0)
        qol_score = float((self.food_eaten * 20.0) + (lifespan_fraction * 100.0) + (territory_cov * 50.0) + (self.tiger_dodges * 5.0))

        info = {
            "food_eaten": self.food_eaten,
            "energy": self.goat_energy,
            "step": self.current_step,
            "died_by_tiger": died_by_tiger,
            "starved": (self.goat_energy <= 0.0 and not died_by_tiger),
            "lifespan_fraction": lifespan_fraction,
            "territory_coverage": territory_cov,
            "tiger_dodges": self.tiger_dodges,
            "qol_score": qol_score,
        }

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        # Grass
        diff_f = self.food_positions - self.goat_pos
        dists_f = np.linalg.norm(diff_f, axis=1)
        within_f = np.where(dists_f <= self.max_vision)[0]
        if len(within_f) > 0:
            closest_idx = within_f[np.argmin(dists_f[within_f])]
            food_dist_norm = min(1.0, dists_f[closest_idx] / self.max_vision)
            self.nearest_food_pos = self.food_positions[closest_idx].copy()
            food_angle_norm = self._calc_angle_norm(diff_f[closest_idx])
        else:
            food_dist_norm = 1.0
            food_angle_norm = 0.0
            self.nearest_food_pos = None

        # Tiger
        pred_positions = np.array([p["pos"] for p in self.predators])
        diff_p = pred_positions - self.goat_pos
        dists_p = np.linalg.norm(diff_p, axis=1)
        within_p = np.where(dists_p <= self.max_vision)[0]
        if len(within_p) > 0:
            closest_p_idx = within_p[np.argmin(dists_p[within_p])]
            pred_dist_norm = min(1.0, dists_p[closest_p_idx] / self.max_vision)
            self.nearest_pred_pos = pred_positions[closest_p_idx].copy()
            pred_angle_norm = self._calc_angle_norm(diff_p[closest_p_idx])
        else:
            pred_dist_norm = 1.0
            pred_angle_norm = 0.0
            self.nearest_pred_pos = None

        energy_norm = max(0.0, min(1.0, self.goat_energy / self.max_energy))
        wall_x_norm = min(self.goat_pos[0], self.width - self.goat_pos[0]) / (self.width / 2.0)
        wall_y_norm = min(self.goat_pos[1], self.height - self.goat_pos[1]) / (self.height / 2.0)
        speed_norm = max(0.0, min(1.0, self.last_action[1]))

        return np.array([
            food_dist_norm, food_angle_norm,
            pred_dist_norm, pred_angle_norm,
            energy_norm, wall_x_norm, wall_y_norm, speed_norm
        ], dtype=np.float32)

    def _calc_angle_norm(self, diff_vec: np.ndarray) -> float:
        target_a = math.atan2(diff_vec[1], diff_vec[0])
        diff_a = target_a - self.goat_heading
        while diff_a > math.pi: diff_a -= 2 * math.pi
        while diff_a < -math.pi: diff_a += 2 * math.pi
        return float(diff_a / math.pi)

    def render(self, surface=None):
        target = surface
        if target is None:
            if self.screen is None:
                pygame.init()
                pygame.font.init()
                pygame.display.set_caption("Gymnasium GoatWorld Environment")
                self.screen = pygame.display.set_mode((self.width, self.height))
                self.clock = pygame.time.Clock()
                self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
                self.small_font = pygame.font.SysFont("Segoe UI", 11)
            target = self.screen

        target.fill((16, 20, 28))

        # Grass
        for fx, fy in self.food_positions:
            pygame.draw.circle(target, (46, 204, 113), (int(fx), int(fy)), 4)

        # Goat
        gx, gy = int(self.goat_pos[0]), int(self.goat_pos[1])
        if self.nearest_food_pos is not None:
            pygame.draw.line(target, (241, 196, 15, 160), (gx, gy), self.nearest_food_pos, 1)
        if self.nearest_pred_pos is not None:
            pygame.draw.line(target, (231, 76, 60, 160), (gx, gy), self.nearest_pred_pos, 1)

        pygame.draw.circle(target, (52, 152, 219), (gx, gy), 8)
        pygame.draw.circle(target, (255, 255, 255), (gx, gy), 8, width=2)
        nx = gx + int(14 * math.cos(self.goat_heading))
        ny = gy + int(14 * math.sin(self.goat_heading))
        pygame.draw.line(target, (255, 255, 255), (gx, gy), (nx, ny), 2)

        # Tigers
        for p in self.predators:
            px, py = int(p["pos"][0]), int(p["pos"][1])
            pygame.draw.circle(target, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(target, (255, 200, 200), (px, py), 9, width=2)

        # Top Telemetry (only if standalone window)
        if surface is None:
            e_pct = max(0.0, min(1.0, self.goat_energy / self.max_energy))
            bar_col = (46, 204, 113) if e_pct > 0.3 else (231, 76, 60)
            pygame.draw.rect(target, (40, 45, 60), (15, 12, 120, 12), border_radius=3)
            pygame.draw.rect(target, bar_col, (15, 12, int(120 * e_pct), 12), border_radius=3)

            info_t = self.font.render(f"Step: {self.current_step}/{self.max_episode_steps} | Grass: {self.food_eaten} | Energy: {self.goat_energy:.1f}", True, (241, 196, 15))
            target.blit(info_t, (150, 10))

            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
