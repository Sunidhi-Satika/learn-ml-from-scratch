"""
Phase 10: Interactive Gymnasium Visual Runner

A visual Pygame application where you can:
1. Play as the goat using Arrow Keys (Manual Human Agent).
2. Press [TAB] to switch control to the Evolved Champion Neural Brain.
3. Watch the live Gymnasium 5-tuple: (obs, reward, terminated, truncated, info) update on every tick!
"""

import os
import sys
import math
import warnings
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

from gym_goat_world import GoatWorldEnv

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
from neural_net import NeuralNet


class InteractiveGymApp:
    def __init__(self, width: int = 1200, height: int = 740):
        self.width = width
        self.height = height
        self.arena_width = 850
        self.hud_width = width - self.arena_width

        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Phase 10: Gymnasium Standardized Runner (Arrow Keys to Play, [TAB] for Neural AI)")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 11)
        self.tiny_font = pygame.font.SysFont("Segoe UI", 10)

        # Standard Gymnasium Environment
        self.env = GoatWorldEnv(width=self.arena_width, height=height, max_episode_steps=500)

        # Load Evolved Neural Brain
        checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
        self.neural_brain = NeuralNet(8, 8, 2)
        self.has_neural = False
        if os.path.exists(checkpoint_path):
            self.neural_brain.set_weights_flat(np.load(checkpoint_path))
            self.has_neural = True

        self.is_neural_mode = False
        self.current_obs, self.last_info = self.env.reset(seed=42)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self.total_episode_reward = 0.0

    def run(self):
        running = True
        print("\n" + "=" * 70)
        print("🔌 PHASE 10: GYMNASIUM STANDARDIZED HARNESS READY")
        print("=" * 70)
        print("Controls:")
        print(" - [LEFT / RIGHT ARROWS]: Steer Left / Right")
        print(" - [UP ARROW]: Sprint / Throttle Forward")
        print(" - [DOWN ARROW]: Brake / Slow Down")
        print(" - [TAB]: Toggle between Human Keyboard Control and Neural AI Brain")
        print(" - [R]: env.reset()")
        print(" - [ESC]: Exit\n")

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_TAB:
                        self.is_neural_mode = not self.is_neural_mode
                    elif event.key == pygame.K_r:
                        self.current_obs, self.last_info = self.env.reset()
                        self.total_episode_reward = 0.0
                        self.last_reward = 0.0

            # 1. Determine Action from Policy (Human vs Neural Brain)
            if self.is_neural_mode and self.has_neural:
                action = self.neural_brain.forward(self.current_obs)
            else:
                # Human Keyboard Action
                keys = pygame.key.get_pressed()
                steer = 0.0
                throttle = 0.45  # Default cruising speed

                if keys[pygame.K_LEFT]:
                    steer = -1.0
                elif keys[pygame.K_RIGHT]:
                    steer = 1.0

                if keys[pygame.K_UP]:
                    throttle = 1.0
                elif keys[pygame.K_DOWN]:
                    throttle = 0.1

                action = np.array([steer, throttle], dtype=np.float32)

            # 2. Execute Universal Gymnasium Contract: env.step(action)
            if not self.last_terminated and not self.last_truncated:
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                self.current_obs = next_obs
                self.last_reward = reward
                self.last_terminated = terminated
                self.last_truncated = truncated
                self.last_info = info
                self.total_episode_reward += reward

            # 3. Render Screen
            self._render_all(action)
            self.clock.tick(60)

        pygame.quit()

    def _render_all(self, action: np.ndarray):
        self.screen.fill((16, 20, 28))

        # 1. Render Left Arena
        self._render_arena()

        # Divider
        pygame.draw.line(self.screen, (45, 55, 72), (self.arena_width, 0), (self.arena_width, self.height), 2)

        # 2. Render Right Side Gymnasium Telemetry HUD
        self._render_gym_hud(action)

        pygame.display.flip()

    def _render_arena(self):
        # Grass
        for fx, fy in self.env.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # Goat
        gx, gy = int(self.env.goat_pos[0]), int(self.env.goat_pos[1])
        if self.env.nearest_food_pos is not None:
            pygame.draw.line(self.screen, (241, 196, 15, 160), (gx, gy), self.env.nearest_food_pos, 1)
        if self.env.nearest_pred_pos is not None:
            pygame.draw.line(self.screen, (231, 76, 60, 160), (gx, gy), self.env.nearest_pred_pos, 1)

        body_col = (241, 196, 15) if self.is_neural_mode else (52, 152, 219)
        pygame.draw.circle(self.screen, body_col, (gx, gy), 8)
        pygame.draw.circle(self.screen, (255, 255, 255), (gx, gy), 8, width=2)
        nx = gx + int(14 * math.cos(self.env.goat_heading))
        ny = gy + int(14 * math.sin(self.env.goat_heading))
        pygame.draw.line(self.screen, (255, 255, 255), (gx, gy), (nx, ny), 2)

        # Tigers
        for p in self.env.predators:
            px, py = int(p["pos"][0]), int(p["pos"][1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 9, width=2)
            pnx = px + int(13 * math.cos(p["heading"]))
            pny = py + int(13 * math.sin(p["heading"]))
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (pnx, pny), 2)

        # Top Bar
        status_text = "DEAD" if self.last_terminated else ("FINISHED" if self.last_truncated else "RUNNING")
        mode_text = "🤖 Evolved Neural AI" if self.is_neural_mode else "🎮 Human Keyboard Control"
        t_info = self.font.render(f"Step: {self.env.current_step}/{self.env.max_episode_steps} | Mode: {mode_text} | Status: {status_text}", True, (241, 196, 15))
        self.screen.blit(t_info, (15, 12))

    def _render_gym_hud(self, action: np.ndarray):
        hx = self.arena_width + 15

        # Card 1: The Universal Gymnasium 5-Tuple
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, 15, self.hud_width - 30, 200), border_radius=6)
        self.screen.blit(self.title_font.render("UNIVERSAL GYM 5-TUPLE", True, (241, 196, 15)), (hx + 12, 22))

        tuple_code = "obs, reward, terminated, truncated, info = env.step(action)"
        self.screen.blit(self.tiny_font.render(tuple_code, True, (150, 175, 205)), (hx + 12, 46))

        # Reward Readouts
        r_col = (46, 204, 113) if self.last_reward >= 0 else (231, 76, 60)
        self.screen.blit(self.small_font.render(f"Step Reward (r_t): {self.last_reward:+.2f}", True, r_col), (hx + 12, 70))
        self.screen.blit(self.small_font.render(f"Episode Return (G_t): {self.total_episode_reward:+.1f}", True, (241, 196, 15)), (hx + 12, 92))

        # Flags
        t_str = f"Terminated: {self.last_terminated} (Died/Eaten)"
        tr_str = f"Truncated:  {self.last_truncated} (Max Steps)"
        self.screen.blit(self.small_font.render(t_str, True, (231, 76, 60) if self.last_terminated else (200, 215, 235)), (hx + 12, 118))
        self.screen.blit(self.small_font.render(tr_str, True, (200, 215, 235)), (hx + 12, 138))
        self.screen.blit(self.tiny_font.render(f"info: {self.last_info}", True, (160, 180, 200)), (hx + 12, 164))

        # Card 2: Observation Space Vector (Box(8,))
        y_obs = 230
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_obs, self.hud_width - 30, 220), border_radius=6)
        self.screen.blit(self.font.render("Observation Space: Box(8,)", True, (241, 196, 15)), (hx + 12, y_obs + 10))

        obs_labels = [
            "s[0] Grass Dist",
            "s[1] Grass Angle",
            "s[2] Tiger Dist",
            "s[3] Tiger Angle",
            "s[4] Energy Level",
            "s[5] Wall Dist X",
            "s[6] Wall Dist Y",
            "s[7] Current Speed",
        ]

        for i in range(8):
            val = self.current_obs[i]
            lbl = self.tiny_font.render(f"{obs_labels[i]}:", True, (180, 200, 225))
            val_lbl = self.tiny_font.render(f"{val:+.3f}", True, (241, 196, 15))
            self.screen.blit(lbl, (hx + 12, y_obs + 36 + i * 22))
            self.screen.blit(val_lbl, (hx + 160, y_obs + 36 + i * 22))

        # Card 3: Action Space (Box(2,))
        y_act = 465
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_act, self.hud_width - 30, 110), border_radius=6)
        self.screen.blit(self.font.render("Action Space: Box(2,)", True, (241, 196, 15)), (hx + 12, y_act + 10))

        steer_val = float(action[0])
        throttle_val = float(action[1])
        s_text = "LEFT" if steer_val < -0.1 else ("RIGHT" if steer_val > 0.1 else "STRAIGHT")

        self.screen.blit(self.small_font.render(f"a[0] Steering: {s_text} ({steer_val:+.2f})", True, (220, 230, 245)), (hx + 12, y_act + 38))
        self.screen.blit(self.small_font.render(f"a[1] Throttle: {throttle_val * 100:.0f}%", True, (46, 204, 113)), (hx + 12, y_act + 62))

        # Controls Hint
        y_hint = self.height - 145
        pygame.draw.rect(self.screen, (22, 27, 38), (hx, y_hint, self.hud_width - 30, 130), border_radius=6)
        self.screen.blit(self.font.render("Interactive Controls:", True, (241, 196, 15)), (hx + 12, y_hint + 10))
        self.screen.blit(self.small_font.render("[TAB] Toggle Human vs Neural AI", True, (241, 196, 15)), (hx + 12, y_hint + 34))
        self.screen.blit(self.small_font.render("[ARROWS] Steer & Throttle manually", True, (200, 215, 235)), (hx + 12, y_hint + 56))
        self.screen.blit(self.small_font.render("[R] env.reset() to restart episode", True, (200, 215, 235)), (hx + 12, y_hint + 78))
        self.screen.blit(self.tiny_font.render("Standard Farama Gymnasium API Contract", True, (150, 165, 185)), (hx + 12, y_hint + 102))


def main():
    app = InteractiveGymApp(width=1200, height=740)
    app.run()


if __name__ == "__main__":
    main()
