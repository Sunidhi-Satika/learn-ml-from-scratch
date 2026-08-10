"""
Phase 09: Interactive Generalization Arena & World Switcher

A visual Pygame application where you can:
1. Drop the champion goat into 4 different worlds [1, 2, 3, 4] in real-time.
2. Toggle between Evolved Champion Brain, Hand-Tuned Brain, and Random Brain [B].
3. Watch the goat adapt, evade, starve, or get trapped by interior walls!
"""

import os
import sys
import math
import warnings
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_08_neuroevolution")))

from neural_net import NeuralNet
from neural_creature import NeuralCreature
from inspect_brain import create_hand_tuned_brain
from world_environments import get_world_environments, EnvironmentConfig


class GeneralizationDemoApp:
    def __init__(self, width: int = 1200, height: int = 740):
        self.width = width
        self.height = height
        self.arena_width = 850
        self.hud_width = width - self.arena_width

        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Phase 09: Generalization & Overfitting Arena (Switch worlds with [1, 2, 3, 4])")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 11)
        self.tiny_font = pygame.font.SysFont("Segoe UI", 10)

        self.environments = get_world_environments()
        self.current_env_key = "meadow"
        self.current_env = self.environments[self.current_env_key]

        # Load Brains
        checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
        self.evolved_brain = NeuralNet(8, 8, 2)
        if os.path.exists(checkpoint_path):
            self.evolved_brain.set_weights_flat(np.load(checkpoint_path))

        self.hand_tuned_brain = create_hand_tuned_brain()
        self.random_brain = NeuralNet(8, 8, 2)

        self.brain_modes = ["Evolved Champion Brain", "Hand-Tuned Brain", "Random Untrained Brain"]
        self.active_brain_idx = 0

        self.reset_environment()

    @property
    def active_brain(self) -> NeuralNet:
        if self.active_brain_idx == 0:
            return self.evolved_brain
        elif self.active_brain_idx == 1:
            return self.hand_tuned_brain
        else:
            return self.random_brain

    def reset_environment(self):
        env = self.current_env
        self.food_positions = np.random.uniform([40, 50], [self.arena_width - 40, self.height - 40], size=(env.num_food, 2))
        self.creature = NeuralCreature(
            position=np.array([self.arena_width / 2.0, self.height / 2.0]),
            brain=self.active_brain,
            name=self.brain_modes[self.active_brain_idx],
        )

        self.predators = []
        min_safe_dist = 200.0
        for _ in range(env.num_predators):
            p_pos = None
            for _attempt in range(100):
                candidate = np.random.uniform([50, 50], [self.arena_width - 50, self.height - 50])
                if np.linalg.norm(candidate - self.creature.position) >= min_safe_dist:
                    p_pos = candidate
                    break
            if p_pos is None:
                p_pos = np.array([50.0, 50.0])
            self.predators.append({
                "pos": p_pos,
                "heading": np.random.uniform(-np.pi, np.pi),
                "speed": env.predator_speed,
                "vision": env.predator_vision,
            })

    def run(self):
        running = True
        print("\n" + "=" * 70)
        print("🌍 PHASE 09: GENERALIZATION ARENA READY")
        print("=" * 70)
        print("Controls:")
        print(" - [1]: Switch to 1. The Training Meadow (Baseline)")
        print(" - [2]: Switch to 2. The Tiger Den (5 Fast Tigers!)")
        print(" - [3]: Switch to 3. The Barren Desert (Only 10 Grass)")
        print(" - [4]: Switch to 4. The Labyrinth (Interior Obstacle Walls)")
        print(" - [B]: Toggle Active Brain (Champion vs Hand-Tuned vs Random)")
        print(" - [R]: Reset current world simulation")
        print(" - [ESC]: Exit\n")

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.current_env_key = "meadow"
                        self.current_env = self.environments["meadow"]
                        self.reset_environment()
                    elif event.key == pygame.K_2:
                        self.current_env_key = "tiger_den"
                        self.current_env = self.environments["tiger_den"]
                        self.reset_environment()
                    elif event.key == pygame.K_3:
                        self.current_env_key = "barren_desert"
                        self.current_env = self.environments["barren_desert"]
                        self.reset_environment()
                    elif event.key == pygame.K_4:
                        self.current_env_key = "labyrinth"
                        self.current_env = self.environments["labyrinth"]
                        self.reset_environment()
                    elif event.key == pygame.K_b:
                        self.active_brain_idx = (self.active_brain_idx + 1) % len(self.brain_modes)
                        self.reset_environment()
                    elif event.key == pygame.K_r:
                        self.reset_environment()

            self._step_world()
            self._render_all()
            self.clock.tick(60)

        pygame.quit()

    def _step_world(self):
        env = self.current_env
        c = self.creature

        if c.is_alive:
            p_positions = np.array([p["pos"] for p in self.predators])
            c.sense(self.food_positions, p_positions, self.arena_width, self.height)
            c.act(self.arena_width, self.height)

            # Labyrinth Obstacle Handling
            for (ox1, oy1, ox2, oy2) in env.obstacles:
                if ox1 <= c.position[0] <= ox2 and oy1 <= c.position[1] <= oy2:
                    c.heading = math.pi - c.heading
                    c.position[0] = ox1 - 5 if c.position[0] < (ox1 + ox2) / 2 else ox2 + 5

            # Move Predators
            for p in self.predators:
                diff = c.position - p["pos"]
                dist = np.linalg.norm(diff)
                if dist <= p["vision"]:
                    target_a = math.atan2(diff[1], diff[0])
                    diff_a = target_a - p["heading"]
                    while diff_a > math.pi: diff_a -= 2 * math.pi
                    while diff_a < -math.pi: diff_a += 2 * math.pi
                    p["heading"] += max(-0.14, min(0.14, diff_a))

                p["pos"][0] += p["speed"] * math.cos(p["heading"])
                p["pos"][1] += p["speed"] * math.sin(p["heading"])

                if p["pos"][0] <= 15 or p["pos"][0] >= self.arena_width - 15: p["heading"] = math.pi - p["heading"]
                if p["pos"][1] <= 15 or p["pos"][1] >= self.height - 15: p["heading"] = -p["heading"]

                if np.linalg.norm(p["pos"] - c.position) <= 16.0:
                    c.kill()
                    break

            # Food eating
            dists_f = np.linalg.norm(self.food_positions - c.position, axis=1)
            eaten = np.where(dists_f <= 12.0)[0]
            for f_idx in eaten:
                c.eat(40.0)
                self.food_positions[f_idx] = np.random.uniform([40, 50], [self.arena_width - 40, self.height - 40])

    def _render_all(self):
        self.screen.fill((16, 20, 28))
        env = self.current_env
        c = self.creature

        # 1. Draw Obstacles (if any)
        for (ox1, oy1, ox2, oy2) in env.obstacles:
            pygame.draw.rect(self.screen, (100, 70, 140), (ox1, oy1, ox2 - ox1, oy2 - oy1), border_radius=4)
            pygame.draw.rect(self.screen, (180, 140, 230), (ox1, oy1, ox2 - ox1, oy2 - oy1), width=2, border_radius=4)

        # 2. Draw Grass (Emerald)
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # 3. Draw Goat
        cx, cy = int(c.position[0]), int(c.position[1])
        if c.is_alive:
            # Sight lines
            if c.nearest_food_pos is not None:
                pygame.draw.line(self.screen, (241, 196, 15, 160), (cx, cy), c.nearest_food_pos, 1)
            if c.nearest_predator_pos is not None:
                pygame.draw.line(self.screen, (231, 76, 60, 160), (cx, cy), c.nearest_predator_pos, 1)

            pygame.draw.circle(self.screen, (52, 152, 219), (cx, cy), 8)
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 8, width=2)
            nx = cx + int(13 * math.cos(c.heading))
            ny = cy + int(13 * math.sin(c.heading))
            pygame.draw.line(self.screen, (255, 255, 255), (cx, cy), (nx, ny), 2)

            # Energy bar
            e_pct = max(0.0, min(1.0, c.energy / c.max_energy))
            b_col = (46, 204, 113) if e_pct > 0.3 else (231, 76, 60)
            pygame.draw.rect(self.screen, (30, 30, 30), (cx - 12, cy - 14, 24, 3))
            pygame.draw.rect(self.screen, b_col, (cx - 12, cy - 14, int(24 * e_pct), 3))
        else:
            pygame.draw.circle(self.screen, (80, 80, 90), (cx, cy), 6)

        # 4. Draw Predators (Tigers)
        for p in self.predators:
            px, py = int(p["pos"][0]), int(p["pos"][1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 9, width=2)
            pnx = px + int(13 * math.cos(p["heading"]))
            pny = py + int(13 * math.sin(p["heading"]))
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (pnx, pny), 2)

        # Divider
        pygame.draw.line(self.screen, (45, 55, 72), (self.arena_width, 0), (self.arena_width, self.height), 2)

        # 5. Right Side Telemetry HUD
        self._render_hud()

        pygame.display.flip()

    def _render_hud(self):
        env = self.current_env
        c = self.creature
        hx = self.arena_width + 15

        # World Banner
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, 15, self.hud_width - 30, 115), border_radius=6)
        w_title = self.title_font.render(env.name, True, env.theme_color)
        self.screen.blit(w_title, (hx + 12, 22))

        desc_lbl = self.small_font.render(env.description[:42], True, (200, 215, 235))
        self.screen.blit(desc_lbl, (hx + 12, 48))
        if len(env.description) > 42:
            self.screen.blit(self.small_font.render(env.description[42:], True, (200, 215, 235)), (hx + 12, 65))

        self.screen.blit(self.tiny_font.render(f"Tigers: {env.num_predators} (Spd {env.predator_speed}) | Grass: {env.num_food}", True, (241, 196, 15)), (hx + 12, 95))

        # Active Brain Card
        y_b = 145
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_b, self.hud_width - 30, 110), border_radius=6)
        self.screen.blit(self.font.render("Active Brain Architecture:", True, (241, 196, 15)), (hx + 12, y_b + 10))
        b_name_lbl = self.small_font.render(self.brain_modes[self.active_brain_idx], True, (46, 204, 113) if self.active_brain_idx == 0 else (230, 230, 230))
        self.screen.blit(b_name_lbl, (hx + 12, y_b + 34))

        status = "ALIVE" if c.is_alive else "DEAD (Eaten/Starved)"
        st_col = (46, 204, 113) if c.is_alive else (231, 76, 60)
        self.screen.blit(self.small_font.render(f"Status: {status}", True, st_col), (hx + 12, y_b + 58))
        self.screen.blit(self.small_font.render(f"Grass Eaten: {c.food_eaten} | Lifespan: {c.age} steps", True, (200, 215, 235)), (hx + 12, y_b + 80))

        # Controls & World Switcher Guide
        y_c = 270
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_c, self.hud_width - 30, 250), border_radius=6)
        self.screen.blit(self.font.render("World Switcher Hotkeys:", True, (241, 196, 15)), (hx + 12, y_c + 12))

        worlds_guide = [
            ("[1] Training Meadow", "Baseline (50 Grass, 2 Tigers)"),
            ("[2] The Tiger Den", "Extreme (5 Fast Tigers)"),
            ("[3] Barren Desert", "Scarcity (10 Sparse Grass)"),
            ("[4] The Labyrinth", "Obstacles (Interior Walls)"),
            ("[B] Toggle Brain", "Champion / Hand-Tuned / Random"),
            ("[R] Reset World", "Respawn positions"),
        ]

        for i, (k_txt, desc_txt) in enumerate(worlds_guide):
            k_col = (241, 196, 15) if (i == 0 and self.current_env_key == "meadow") or (i == 1 and self.current_env_key == "tiger_den") or (i == 2 and self.current_env_key == "barren_desert") or (i == 3 and self.current_env_key == "labyrinth") else (180, 200, 225)
            self.screen.blit(self.small_font.render(k_txt, True, k_col), (hx + 12, y_c + 42 + i * 32))
            self.screen.blit(self.tiny_font.render(desc_txt, True, (150, 165, 185)), (hx + 130, y_c + 44 + i * 32))

        # Bottom Concept Note
        y_bot = self.height - 180
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_bot, self.hud_width - 30, 160), border_radius=6)
        self.screen.blit(self.font.render("💡 ML Concept: Generalization", True, (241, 196, 15)), (hx + 12, y_bot + 10))
        self.screen.blit(self.tiny_font.render("- Training World = Training Dataset", True, (200, 215, 235)), (hx + 12, y_bot + 35))
        self.screen.blit(self.tiny_font.render("- Test Worlds = Unseen Test Dataset", True, (200, 215, 235)), (hx + 12, y_bot + 55))
        self.screen.blit(self.tiny_font.render("- If the goat dies in Worlds 2, 3, 4,", True, (231, 76, 60)), (hx + 12, y_bot + 75))
        self.screen.blit(self.tiny_font.render("  it overfitted to World 1!", True, (231, 76, 60)), (hx + 12, y_bot + 95))
        self.screen.blit(self.tiny_font.render("- True AI learns robust survival rules.", True, (46, 204, 113)), (hx + 12, y_bot + 120))


def main():
    app = GeneralizationDemoApp(width=1200, height=740)
    app.run()


if __name__ == "__main__":
    main()
