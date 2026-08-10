"""
Phase 12: Interactive Visual Demo with Calculus-Trained Goat

Watch our Calculus-Trained Neural Goat (trained via Gradient Descent) navigate the
arena in real time, exhibiting razor-sharp steering and tiger evasion learned directly from data!
"""

import os
import sys
import math
import warnings
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_10_env_interfaces")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))

from gym_goat_world import GoatWorldEnv
from neural_net import NeuralNet


class TrainedGoatDemoApp:
    def __init__(self, width: int = 1200, height: int = 740):
        self.width = width
        self.height = height
        self.arena_width = 850
        self.hud_width = width - self.arena_width

        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Phase 12: Calculus-Trained Goat in Gymnasium World")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 11)
        self.tiny_font = pygame.font.SysFont("Segoe UI", 10)

        self.env = GoatWorldEnv(width=self.arena_width, height=height, max_episode_steps=500)

        # Load Trained Brain
        checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "calculus_trained_brain.npy"))
        self.trained_brain = NeuralNet(8, 8, 2)
        if os.path.exists(checkpoint_path):
            self.trained_brain.set_weights_flat(np.load(checkpoint_path))
            print(f" -> Loaded Calculus-Trained Brain Checkpoint from: {checkpoint_path}")

        self.random_brain = NeuralNet(8, 8, 2)
        self.is_trained_mode = True

        self.obs, self.info = self.env.reset(seed=42)
        self.current_action = np.zeros(2)
        self.total_reward = 0.0

    def run(self):
        running = True
        print("\n" + "=" * 70)
        print("🚀 PHASE 12: CALCULUS-TRAINED GOAT DEMO READY")
        print("=" * 70)
        print("Controls:")
        print(" - [TAB]: Toggle between Calculus-Trained Brain and Random Brain")
        print(" - [R]: Reset world episode")
        print(" - [ESC]: Exit\n")

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_TAB:
                        self.is_trained_mode = not self.is_trained_mode
                    elif event.key == pygame.K_r:
                        self.obs, self.info = self.env.reset()
                        self.total_reward = 0.0

            # Forward pass through active brain
            active_brain = self.trained_brain if self.is_trained_mode else self.random_brain
            self.current_action = active_brain.forward(self.obs)

            # Step Environment
            self.obs, reward, terminated, truncated, self.info = self.env.step(self.current_action)
            self.total_reward += reward

            if terminated or truncated:
                self.obs, self.info = self.env.reset()
                self.total_reward = 0.0

            self._render_all()
            self.clock.tick(60)

        pygame.quit()

    def _render_all(self):
        self.screen.fill((16, 20, 28))

        # 1. Grass
        for fx, fy in self.env.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # 2. Goat
        gx, gy = int(self.env.goat_pos[0]), int(self.env.goat_pos[1])
        if self.env.nearest_food_pos is not None:
            pygame.draw.line(self.screen, (241, 196, 15, 160), (gx, gy), self.env.nearest_food_pos, 1)
        if self.env.nearest_pred_pos is not None:
            pygame.draw.line(self.screen, (231, 76, 60, 160), (gx, gy), self.env.nearest_pred_pos, 1)

        body_col = (46, 204, 113) if self.is_trained_mode else (231, 76, 60)
        pygame.draw.circle(self.screen, body_col, (gx, gy), 8)
        pygame.draw.circle(self.screen, (255, 255, 255), (gx, gy), 8, width=2)
        nx = gx + int(14 * math.cos(self.env.goat_heading))
        ny = gy + int(14 * math.sin(self.env.goat_heading))
        pygame.draw.line(self.screen, (255, 255, 255), (gx, gy), (nx, ny), 2)

        # 3. Tigers
        for p in self.env.predators:
            px, py = int(p["pos"][0]), int(p["pos"][1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 9, width=2)

        # Divider
        pygame.draw.line(self.screen, (45, 55, 72), (self.arena_width, 0), (self.arena_width, self.height), 2)

        # 4. Telemetry HUD
        self._render_hud()

        pygame.display.flip()

    def _render_hud(self):
        hx = self.arena_width + 15

        # Banner
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, 15, self.hud_width - 30, 120), border_radius=6)
        mode_title = "🧠 CALCULUS-TRAINED AI" if self.is_trained_mode else "🎲 RANDOM UNTRAINED BRAIN"
        title_col = (46, 204, 113) if self.is_trained_mode else (231, 76, 60)
        self.screen.blit(self.title_font.render(mode_title, True, title_col), (hx + 12, 22))

        desc = "Optimized using Gradient Descent on 2,000 expert imitation samples!" if self.is_trained_mode else "Untrained chaotic weights (spins / hits walls)."
        self.screen.blit(self.small_font.render(desc[:40], True, (200, 215, 235)), (hx + 12, 48))
        if len(desc) > 40:
            self.screen.blit(self.small_font.render(desc[40:], True, (200, 215, 235)), (hx + 12, 66))

        self.screen.blit(self.tiny_font.render(f"Episode Return: {self.total_reward:+.1f} | Grass Eaten: {self.info.get('food_eaten', 0)}", True, (241, 196, 15)), (hx + 12, 95))

        # Live Gauges
        y_g = 150
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_g, self.hud_width - 30, 125), border_radius=6)
        self.screen.blit(self.font.render("Real-Time Motor Actions:", True, (241, 196, 15)), (hx + 12, y_g + 10))

        steer = float(self.current_action[0])
        throttle = float(self.current_action[1])
        s_txt = "LEFT" if steer < -0.1 else ("RIGHT" if steer > 0.1 else "STRAIGHT")

        self.screen.blit(self.small_font.render(f"Steering Torque: {s_txt} ({steer:+.2f})", True, (220, 230, 245)), (hx + 12, y_g + 36))
        bar_w = 160
        bar_x = hx + 12
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, y_g + 58, bar_w, 10), border_radius=3)
        needle_x = bar_x + int((steer + 1.0) / 2.0 * bar_w)
        pygame.draw.circle(self.screen, (241, 196, 15), (needle_x, y_g + 63), 6)

        self.screen.blit(self.small_font.render(f"Speed Throttle: {throttle * 100:.0f}%", True, (46, 204, 113)), (hx + 12, y_g + 78))
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, y_g + 100, bar_w, 10), border_radius=3)
        pygame.draw.rect(self.screen, (46, 204, 113), (bar_x, y_g + 100, int(throttle * bar_w), 10), border_radius=3)

        # Controls
        y_ctrl = 290
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_ctrl, self.hud_width - 30, 110), border_radius=6)
        self.screen.blit(self.font.render("Hotkeys:", True, (241, 196, 15)), (hx + 12, y_ctrl + 10))
        self.screen.blit(self.small_font.render("[TAB] Toggle Trained vs Random Brain", True, (241, 196, 15)), (hx + 12, y_ctrl + 34))
        self.screen.blit(self.small_font.render("[R] Reset simulation episode", True, (200, 215, 235)), (hx + 12, y_ctrl + 56))
        self.screen.blit(self.small_font.render("[ESC] Exit application", True, (200, 215, 235)), (hx + 12, y_ctrl + 78))


def main():
    app = TrainedGoatDemoApp(width=1200, height=740)
    app.run()


if __name__ == "__main__":
    main()
