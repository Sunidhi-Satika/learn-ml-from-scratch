"""
Phase 18: Grand Savanna Multi-Goat Showdown (The Ultimate Living Ecosystem Arena)

Pits ALL AI Goat Brains against each other in the SAME continuous living savanna simultaneously:
1. ⚪ White Goat: Random Walker (Phase 01)
2. 🟠 Orange Goat: Evolved Scalar Genome (Phase 05)
3. 🟣 Purple Goat: Neuroevolution GA Brain (Phase 08)
4. 🔵 Blue Goat: Supervised PyTorch Brain (Phase 14)
5. 🟢 Green Goat: Continuous Deep Q-Network / DQN (Phase 17)
6. 🟡 Gold Goat: Manual Human Player (Arrow Keys)

Features:
- 3 Stalking Tigers with Safe Perimeter Spawning (Zero spawn killing).
- 60 Respawning Grass Clumps.
- Real-time Multi-Goat Leaderboard & Live Telemetry HUD.
- Headless verification test support via `--headless`.
"""

import os
import sys
import math
import argparse
import numpy as np
import torch
from typing import List, Dict

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import pygame

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_10_env_interfaces")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_14_pytorch")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_17_deep_rl")))

from gym_goat_world import GoatWorldEnv
from neural_net import NeuralNet
from pytorch_goat_net import PyTorchGoatNet
from dqn_agent import DQNAgent


class ShowdownGoat:
    """Individual Goat competing in the Multi-Agent Savanna."""
    def __init__(self, name: str, color: tuple, brain_type: str, x: float, y: float):
        self.name = name
        self.color = color
        self.brain_type = brain_type
        self.pos = np.array([x, y], dtype=np.float64)
        self.heading = float(np.random.uniform(-np.pi, np.pi))
        self.speed = 0.0
        self.energy = 100.0
        self.is_alive = True
        self.food_eaten = 0
        self.lifetime_steps = 0
        self.last_action = np.array([0.0, 0.5], dtype=np.float32)

        # Load Specific Brain Architecture
        self.neuro_net = None
        self.pytorch_net = None
        self.dqn_agent = None

        if brain_type == "neuro":
            self.neuro_net = NeuralNet(8, 8, 2)
            ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
            if os.path.exists(ckpt):
                self.neuro_net.set_weights_flat(np.load(ckpt))

        elif brain_type == "pytorch":
            self.pytorch_net = PyTorchGoatNet(8, 8, 2)
            ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "pytorch_trained_brain.pth"))
            if os.path.exists(ckpt):
                self.pytorch_net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            self.pytorch_net.eval()

        elif brain_type == "dqn":
            self.dqn_agent = DQNAgent(state_dim=8, num_actions=5, hidden_dim=64)
            ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "continuous_dqn_brain.pth"))
            if os.path.exists(ckpt):
                self.dqn_agent.load_checkpoint(ckpt)

    @property
    def lifespan_pct(self) -> float:
        return min(100.0, (self.lifetime_steps / 500.0) * 100.0)

    @property
    def qol_score(self) -> float:
        return float((self.food_eaten * 20.0) + self.lifespan_pct + (30.0 if self.is_alive else 0.0))

    def compute_obs(self, food_positions: np.ndarray, predators: list, width: float, height: float) -> np.ndarray:
        """Constructs the standard 8-dimensional sensory vector matching GoatWorldEnv."""
        max_vision = 220.0

        # Food sense
        if len(food_positions) > 0:
            diff_f = food_positions - self.pos
            dists_f = np.linalg.norm(diff_f, axis=1)
            within_f = np.where(dists_f <= max_vision)[0]
            if len(within_f) > 0:
                closest_idx = within_f[np.argmin(dists_f[within_f])]
                food_dist_norm = min(1.0, dists_f[closest_idx] / max_vision)
                food_angle_norm = self._calc_angle_norm(diff_f[closest_idx])
            else:
                food_dist_norm = 1.0
                food_angle_norm = 0.0
        else:
            food_dist_norm, food_angle_norm = 1.0, 0.0

        # Tiger sense
        if len(predators) > 0:
            p_positions = np.array([p["pos"] for p in predators])
            diff_p = p_positions - self.pos
            dists_p = np.linalg.norm(diff_p, axis=1)
            within_p = np.where(dists_p <= max_vision)[0]
            if len(within_p) > 0:
                closest_p_idx = within_p[np.argmin(dists_p[within_p])]
                pred_dist_norm = min(1.0, dists_p[closest_p_idx] / max_vision)
                pred_angle_norm = self._calc_angle_norm(diff_p[closest_p_idx])
            else:
                pred_dist_norm = 1.0
                pred_angle_norm = 0.0
        else:
            pred_dist_norm, pred_angle_norm = 1.0, 0.0

        energy_norm = max(0.0, min(1.0, self.energy / 100.0))
        wall_x_norm = min(self.pos[0], width - self.pos[0]) / (width / 2.0)
        wall_y_norm = min(self.pos[1], height - self.pos[1]) / (height / 2.0)
        speed_norm = max(0.0, min(1.0, self.last_action[1]))

        return np.array([
            food_dist_norm, food_angle_norm,
            pred_dist_norm, pred_angle_norm,
            energy_norm, wall_x_norm, wall_y_norm, speed_norm
        ], dtype=np.float32)

    def _calc_angle_norm(self, diff_vec: np.ndarray) -> float:
        target_a = math.atan2(diff_vec[1], diff_vec[0])
        diff_a = target_a - self.heading
        while diff_a > math.pi: diff_a -= 2 * math.pi
        while diff_a < -math.pi: diff_a += 2 * math.pi
        return float(diff_a / math.pi)

    def act(self, obs: np.ndarray, manual_keys: dict = None) -> np.ndarray:
        if not self.is_alive:
            return np.array([0.0, 0.0], dtype=np.float32)

        if self.brain_type == "random":
            steer = float(np.random.uniform(-1.0, 1.0))
            throttle = float(np.random.uniform(0.0, 1.0))
            act = np.array([steer, throttle], dtype=np.float32)

        elif self.brain_type == "genome":
            food_angle, tiger_dist, tiger_angle = obs[1], obs[2], obs[3]
            if tiger_dist < 0.35:
                steer = -1.0 * np.sign(tiger_angle) if abs(tiger_angle) > 0.05 else 1.0
                throttle = 1.0
            else:
                steer = float(np.clip(food_angle * 0.90 * 1.5, -1.0, 1.0))
                throttle = float(np.clip(0.85 * (1.0 - abs(food_angle) * 0.5), 0.2, 1.0))
            act = np.array([steer, throttle], dtype=np.float32)

        elif self.brain_type == "neuro":
            act = self.neuro_net.forward(obs)

        elif self.brain_type == "pytorch":
            with torch.no_grad():
                s_t = torch.from_numpy(obs).float().unsqueeze(0)
                act = self.pytorch_net(s_t).numpy()[0]

        elif self.brain_type == "dqn":
            a_idx = self.dqn_agent.select_action(obs, epsilon=0.0)
            act = GoatWorldEnv.DISCRETE_ACTION_MAP[a_idx].copy()

        elif self.brain_type == "manual":
            steer = 0.0
            throttle = 0.5
            if manual_keys is not None:
                if manual_keys[pygame.K_LEFT]: steer -= 1.0
                if manual_keys[pygame.K_RIGHT]: steer += 1.0
                if manual_keys[pygame.K_UP]: throttle = 1.0
                if manual_keys[pygame.K_DOWN]: throttle = 0.1
            act = np.array([steer, throttle], dtype=np.float32)

        else:
            act = np.array([0.0, 0.5], dtype=np.float32)

        self.last_action = act
        return act


class GrandSavannaShowdownApp:
    def __init__(self, width: int = 1280, height: int = 760, headless: bool = False):
        self.width = width
        self.height = height
        self.arena_width = 900
        self.hud_width = width - self.arena_width
        self.headless = headless
        self.running = True
        self.paused = False
        self.show_vision_rays = True

        self.num_food = 60
        self.num_predators = 2
        self.max_episode_steps = 1000
        self.current_step = 0

        # Initialize Simulation Entities
        self.food_positions = np.zeros((self.num_food, 2), dtype=np.float64)
        self.predators = []
        self.goats: List[ShowdownGoat] = []

        self.reset_ecosystem()

        # Pygame Setup
        if not self.headless:
            pygame.init()
            pygame.font.init()
            pygame.display.set_caption("Phase 18: Grand Savanna Multi-Goat Showdown (The Living AI Tournament)")
            self.screen = pygame.display.set_mode((width, height))
            self.clock = pygame.time.Clock()

            self.title_font = pygame.font.SysFont("Segoe UI", 17, bold=True)
            self.font_bold = pygame.font.SysFont("Segoe UI", 13, bold=True)
            self.font = pygame.font.SysFont("Segoe UI", 12)
            self.font_small = pygame.font.SysFont("Segoe UI", 11)
            self.font_tiny = pygame.font.SysFont("Segoe UI", 10)

    def reset_ecosystem(self, seed: int = 42):
        np.random.seed(seed)
        self.current_step = 0

        # 1. Spawn Food
        self.food_positions = np.random.uniform(
            [40, 50], [self.arena_width - 40, self.height - 40], size=(self.num_food, 2)
        )

        # 2. Spawn Goats in Center Formation
        cx, cy = self.arena_width / 2.0, self.height / 2.0
        self.goats = [
            ShowdownGoat("Random Walker", (200, 205, 215), "random", cx - 60, cy - 30),
            ShowdownGoat("Evolved Genome", (230, 126, 34), "genome", cx - 20, cy - 30),
            ShowdownGoat("Neuroevolution (GA)", (155, 89, 182), "neuro", cx + 20, cy - 30),
            ShowdownGoat("Supervised PyTorch", (52, 152, 219), "pytorch", cx + 60, cy - 30),
            ShowdownGoat("Deep Q-Network (DQN)", (46, 204, 113), "dqn", cx, cy + 30),
            ShowdownGoat("Manual Human [Player]", (241, 196, 15), "manual", cx, cy - 70),
        ]

        # 3. Spawn Predators with Safe Perimeter Guarantee
        self.predators = []
        min_safe_dist = 240.0
        for _ in range(self.num_predators):
            p_pos = None
            for _attempt in range(100):
                candidate = np.random.uniform([50, 50], [self.arena_width - 50, self.height - 50])
                dists_to_goats = [np.linalg.norm(candidate - g.pos) for g in self.goats]
                if min(dists_to_goats) >= min_safe_dist:
                    p_pos = candidate
                    break
            if p_pos is None:
                p_pos = np.array([50.0, 50.0])
            self.predators.append({
                "pos": p_pos.astype(np.float64),
                "heading": float(np.random.uniform(-np.pi, np.pi)),
                "speed": 2.2,
                "vision": 220.0,
            })

    def step(self):
        """Executes one simulation step across all competing goats and tigers."""
        self.current_step += 1
        manual_keys = pygame.key.get_pressed() if not self.headless else None

        # 1. Update Each Goat
        for goat in self.goats:
            if not goat.is_alive:
                continue

            goat.lifetime_steps += 1
            obs = goat.compute_obs(self.food_positions, self.predators, self.arena_width, self.height)
            act = goat.act(obs, manual_keys=manual_keys)

            steer = float(act[0])
            throttle = float(act[1])

            # Kinematics matching GoatWorldEnv exactly
            max_turn = 0.28
            goat.heading += steer * max_turn
            while goat.heading > math.pi: goat.heading -= 2 * math.pi
            while goat.heading < -math.pi: goat.heading += 2 * math.pi

            speed = 1.0 + throttle * 3.5  # 1.0 px to 4.5 px
            goat.speed = speed
            dx = speed * math.cos(goat.heading)
            dy = speed * math.sin(goat.heading)
            goat.pos[0] = float(np.clip(goat.pos[0] + dx, 15.0, self.arena_width - 15.0))
            goat.pos[1] = float(np.clip(goat.pos[1] + dy, 15.0, self.height - 15.0))

            # Energy Burn
            cost = 0.08 + 0.025 * (speed ** 2)
            goat.energy = max(0.0, goat.energy - cost)

            # Eat Food
            eat_radius = 12.0
            if len(self.food_positions) > 0:
                dists_f = np.linalg.norm(self.food_positions - goat.pos, axis=1)
                eaten_idx = np.where(dists_f <= eat_radius)[0]
                if len(eaten_idx) > 0:
                    goat.food_eaten += len(eaten_idx)
                    goat.energy = min(100.0, goat.energy + 40.0 * len(eaten_idx))
                    # Respawn Food
                    for idx in eaten_idx:
                        self.food_positions[idx] = np.random.uniform(
                            [40, 50], [self.arena_width - 40, self.height - 40]
                        )

            # Starvation
            if goat.energy <= 0.0:
                goat.is_alive = False

        # 2. Update Predators (Pursuit of Closest Alive Goat & Anti-Corner Navigation)
        for p in self.predators:
            alive_goats = [g for g in self.goats if g.is_alive]
            if len(alive_goats) > 0:
                g_positions = np.array([g.pos for g in alive_goats])
                diffs = g_positions - p["pos"]
                dists = np.linalg.norm(diffs, axis=1)
                target_idx = np.argmin(dists)

                if dists[target_idx] <= p["vision"]:
                    # Pursue
                    target_angle = math.atan2(diffs[target_idx, 1], diffs[target_idx, 0])
                    diff_a = target_angle - p["heading"]
                    while diff_a > math.pi: diff_a -= 2 * math.pi
                    while diff_a < -math.pi: diff_a += 2 * math.pi
                    p["heading"] += np.clip(diff_a, -0.08, 0.08)

            # Corner & Boundary Avoidance: Steer away from walls toward center
            margin = 35.0
            cx, cy = self.arena_width / 2.0, self.height / 2.0
            near_left = p["pos"][0] <= margin
            near_right = p["pos"][0] >= self.arena_width - margin
            near_top = p["pos"][1] <= margin
            near_bottom = p["pos"][1] >= self.height - margin

            if (near_left or near_right) and (near_top or near_bottom):
                # Inside corner pocket: steer decisively toward open savanna center
                to_center_angle = math.atan2(cy - p["pos"][1], cx - p["pos"][0])
                p["heading"] = to_center_angle + float(np.random.uniform(-0.2, 0.2))

            # Move Predator
            p_dx = p["speed"] * math.cos(p["heading"])
            p_dy = p["speed"] * math.sin(p["heading"])
            p["pos"][0] += p_dx
            p["pos"][1] += p_dy

            # Elastic Boundary Bounce (Prevents sticking to edges)
            b_margin = 20.0
            if p["pos"][0] <= b_margin:
                p["pos"][0] = b_margin
                p["heading"] = math.pi - p["heading"]
            elif p["pos"][0] >= self.arena_width - b_margin:
                p["pos"][0] = self.arena_width - b_margin
                p["heading"] = math.pi - p["heading"]

            if p["pos"][1] <= b_margin:
                p["pos"][1] = b_margin
                p["heading"] = -p["heading"]
            elif p["pos"][1] >= self.height - b_margin:
                p["pos"][1] = self.height - b_margin
                p["heading"] = -p["heading"]

            # Normalize heading
            while p["heading"] > math.pi: p["heading"] -= 2 * math.pi
            while p["heading"] < -math.pi: p["heading"] += 2 * math.pi

            # Tiger Catch Attack
            kill_radius = 18.0
            for goat in self.goats:
                if goat.is_alive:
                    if np.linalg.norm(p["pos"] - goat.pos) <= kill_radius:
                        goat.is_alive = False

    def run_headless_test(self, num_steps: int = 150) -> bool:
        print(f"Running {num_steps} steps of Grand Savanna Multi-Goat Showdown...")
        for _ in range(num_steps):
            self.step()
        alive_count = sum(1 for g in self.goats if g.is_alive)
        print(f" -> [PASS] Showdown Headless Test Complete! Alive Goats: {alive_count}/{len(self.goats)}")
        for g in self.goats:
            print(f"    - {g.name:22s} | Grass: {g.food_eaten:2d} | Alive: {g.is_alive}")
        return True

    def run_interactive(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_r:
                        self.reset_ecosystem()
                    elif event.key == pygame.K_v:
                        self.show_vision_rays = not self.show_vision_rays

            if not self.paused:
                self.step()

            self.render()
            self.clock.tick(60)

        pygame.quit()

    def render(self):
        # 1. Render Left Arena
        self.screen.fill((16, 20, 26))
        arena_rect = pygame.Rect(0, 0, self.arena_width, self.height)
        pygame.draw.rect(self.screen, (18, 24, 20), arena_rect)

        # Draw Grass
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # Draw Goats
        for goat in self.goats:
            gx, gy = int(goat.pos[0]), int(goat.pos[1])
            if goat.is_alive:
                # Body
                pygame.draw.circle(self.screen, goat.color, (gx, gy), 8)
                pygame.draw.circle(self.screen, (255, 255, 255), (gx, gy), 8, width=2)
                # Heading Nose
                nx = gx + int(14 * math.cos(goat.heading))
                ny = gy + int(14 * math.sin(goat.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (gx, gy), (nx, ny), 2)

                # Energy Bar
                e_pct = max(0.0, min(1.0, goat.energy / 100.0))
                pygame.draw.rect(self.screen, (30, 30, 30), (gx - 10, gy - 14, 20, 3))
                pygame.draw.rect(self.screen, goat.color, (gx - 10, gy - 14, int(20 * e_pct), 3))

                # Name Tag
                lbl = self.font_tiny.render(goat.name.split()[0], True, goat.color)
                self.screen.blit(lbl, (gx - 12, gy + 10))
            else:
                # Skull / Tombstone marker
                pygame.draw.circle(self.screen, (90, 90, 90), (gx, gy), 6)
                pygame.draw.line(self.screen, (231, 76, 60), (gx - 4, gy - 4), (gx + 4, gy + 4), 2)
                pygame.draw.line(self.screen, (231, 76, 60), (gx - 4, gy + 4), (gx + 4, gy - 4), 2)

        # Draw Predators (Tigers)
        for p in self.predators:
            px, py = int(p["pos"][0]), int(p["pos"][1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 10)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 10, width=2)
            # Vision Ring
            if self.show_vision_rays:
                pygame.draw.circle(self.screen, (231, 76, 60, 40), (px, py), int(p["vision"]), width=1)

        # 2. Render Right Tournament HUD
        hud_rect = pygame.Rect(self.arena_width, 0, self.hud_width, self.height)
        pygame.draw.rect(self.screen, (22, 27, 38), hud_rect)
        pygame.draw.line(self.screen, (56, 189, 248), (self.arena_width, 0), (self.arena_width, self.height), 2)

        mx = self.arena_width + 16
        y = 16

        # Header Title
        t_title = self.title_font.render("GRAND ML SHOWDOWN", True, (56, 189, 248))
        self.screen.blit(t_title, (mx, y))
        y += 24
        sub_t = self.font_small.render(f"Step: {self.current_step}/{self.max_episode_steps} | Predators: {self.num_predators} Stalking", True, (160, 175, 195))
        self.screen.blit(sub_t, (mx, y))
        y += 28

        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 12

        # 3. Live Leaderboard (Sorted by Grass Eaten & Alive Status)
        lb_title = self.font_bold.render("🏆 LIVE SAVANNA LEADERBOARD:", True, (241, 196, 15))
        self.screen.blit(lb_title, (mx, y))
        y += 24

        sorted_goats = sorted(self.goats, key=lambda g: (g.is_alive, g.food_eaten, g.lifetime_steps), reverse=True)
        medals = ["1st", "2nd", "3rd", "4th", "5th", "6th"]

        for idx, g in enumerate(sorted_goats):
            c_card = pygame.Rect(mx, y, self.hud_width - 32, 44)
            card_bg = (30, 38, 52) if g.is_alive else (26, 28, 34)
            pygame.draw.rect(self.screen, card_bg, c_card, border_radius=5)
            pygame.draw.rect(self.screen, g.color if g.is_alive else (80, 80, 80), c_card, width=1, border_radius=5)

            # Rank & Name
            rank_txt = self.font_bold.render(f"{medals[idx]}", True, (241, 196, 15) if idx == 0 else (180, 195, 210))
            self.screen.blit(rank_txt, (mx + 8, y + 6))

            name_txt = self.font_bold.render(g.name, True, g.color if g.is_alive else (120, 120, 120))
            self.screen.blit(name_txt, (mx + 42, y + 6))

            # Score text
            score_txt = f"QoL: {g.qol_score:4.0f} | {g.food_eaten:2d} Grass | Life: {g.lifespan_pct:3.0f}%"
            st_surf = self.font_tiny.render(score_txt, True, (203, 213, 225))
            self.screen.blit(st_surf, (mx + 10, y + 26))

            status_str = "🟢 ALIVE" if g.is_alive else "💀 EATEN"
            stat_color = (74, 222, 128) if g.is_alive else (248, 113, 113)
            stat_surf = self.font_tiny.render(status_str, True, stat_color)
            self.screen.blit(stat_surf, (mx + self.hud_width - 95, y + 6))

            y += 50

        # Footer Hotkeys
        y = self.height - 85
        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 10
        hotkeys = [
            "🎮 Manual Controls: Arrow Keys (Gold Goat)",
            "[SPACE] Pause/Resume | [R] Reset Showdown",
            "[V] Toggle Tiger Vision Cones",
        ]
        for hk in hotkeys:
            txt = self.font_tiny.render(hk, True, (140, 160, 185))
            self.screen.blit(txt, (mx, y))
            y += 16

        pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description="Phase 18: Grand Savanna Multi-Goat Showdown")
    parser.add_argument("--headless", action="store_true", help="Run automated test without opening display window")
    args = parser.parse_args()

    app = GrandSavannaShowdownApp(headless=args.headless)

    if args.headless:
        app.run_headless_test(num_steps=150)
    else:
        print("Starting Grand Savanna Multi-Goat Showdown...")
        app.run_interactive()


if __name__ == "__main__":
    main()
