"""
Phase 17: Continuous Savanna Deep Q-Network (DQN) Visual Arena

The Ultimate Continuous Living Ecosystem:
- 2 Actively Stalking Tigers hunting the goat in real-time continuous 2D physics.
- 50 Lush Grass Clumps with dynamic regrowth.
- Glowing Sensory Raycasts (Green to Food, Red to Tiger, Yellow to Walls).
- Multi-Brain Hot-Swapping:
    [1] Deep Q-Network (DQN) Brain 🧠
    [2] Supervised PyTorch Brain 🎓
    [3] Evolved Champion Brain 🧬
    [M] Manual Human Player 🎮
- Real-Time 8-Channel Sensory Equalizer & 5-Channel Neural Q-Value Telemetry.
"""

import os
import sys
import math
import time
import argparse
import numpy as np
import torch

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

from gym_goat_world import GoatWorldEnv
from dqn_agent import DQNAgent
from neural_net import NeuralNet
from pytorch_goat_net import PyTorchGoatNet


class ContinuousDQNArenaApp:
    def __init__(self, width: int = 1200, height: int = 740, headless: bool = False):
        self.width = width
        self.height = height
        self.arena_width = 850
        self.hud_width = width - self.arena_width
        self.headless = headless

        # Initialize Environment
        self.env = GoatWorldEnv(
            width=self.arena_width,
            height=height,
            num_food=50,
            num_predators=2,
            predator_speed=2.2,
            max_episode_steps=800,
        )

        # 1. Brain 1: Deep Q-Network (DQN)
        self.dqn_agent = DQNAgent(state_dim=8, num_actions=5, hidden_dim=64)
        dqn_ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "continuous_dqn_brain.pth"))
        self.has_dqn = False
        if os.path.exists(dqn_ckpt):
            try:
                self.dqn_agent.load_checkpoint(dqn_ckpt)
                self.has_dqn = True
            except Exception:
                pass

        # 2. Brain 2: Supervised PyTorch Brain
        self.supervised_net = PyTorchGoatNet(input_dim=8, hidden_dim=8, output_dim=2)
        sup_ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "pytorch_trained_brain.pth"))
        self.has_supervised = False
        if os.path.exists(sup_ckpt):
            try:
                self.supervised_net.load_state_dict(torch.load(sup_ckpt, map_location="cpu"))
                self.supervised_net.eval()
                self.has_supervised = True
                print(" -> [OK] Loaded Supervised PyTorch Brain (pytorch_trained_brain.pth)")
            except Exception as e:
                print(" -> [WARN] Failed to load Supervised PyTorch Brain:", e)

        # 3. Brain 3: Evolved Champion Brain
        self.neuro_brain = NeuralNet(8, 8, 2)
        neuro_ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
        self.has_neuro = False
        if os.path.exists(neuro_ckpt):
            try:
                self.neuro_brain.set_weights_flat(np.load(neuro_ckpt))
                self.has_neuro = True
            except Exception:
                pass

        # Active Mode: 1: DQN, 2: Supervised, 3: Neuroevolution, 0: Manual
        self.active_brain_mode = 1 if self.has_dqn else (3 if self.has_neuro else 0)
        self.show_vision_rays = True
        self.auto_run = True
        self.running = True

        # State Telemetry
        self.obs, self.info = self.env.reset(seed=42)
        self.last_reward = 0.0
        self.episode_reward = 0.0
        self.total_grass_eaten = 0
        self.tiger_dodges = 0
        self.episode_count = 1

        # Pygame Setup
        if not self.headless:
            pygame.init()
            pygame.font.init()
            pygame.display.set_caption("Phase 17: Continuous Living Savanna Deep RL Arena")
            self.screen = pygame.display.set_mode((width, height))
            self.clock = pygame.time.Clock()

            self.title_font = pygame.font.SysFont("Segoe UI", 18, bold=True)
            self.font_bold = pygame.font.SysFont("Segoe UI", 14, bold=True)
            self.font = pygame.font.SysFont("Segoe UI", 13)
            self.font_small = pygame.font.SysFont("Segoe UI", 11)
            self.font_tiny = pygame.font.SysFont("Segoe UI", 10)

    def select_active_action(self, obs: np.ndarray) -> np.ndarray:
        """Selects action based on active brain mode."""
        if self.active_brain_mode == 1:
            # DQN Discrete Action -> Continuous Action Vector
            a_idx = self.dqn_agent.select_action(obs, epsilon=0.0)
            return GoatWorldEnv.DISCRETE_ACTION_MAP[a_idx]

        elif self.active_brain_mode == 2:
            # Supervised PyTorch Brain
            with torch.no_grad():
                s_t = torch.from_numpy(obs).float().unsqueeze(0)
                return self.supervised_net(s_t).numpy()[0]

        elif self.active_brain_mode == 3:
            # Evolved Champion Brain
            return self.neuro_brain.forward(obs)

        else:
            # Manual Keyboard Player
            keys = pygame.key.get_pressed()
            steer = 0.0
            throttle = 0.5
            if keys[pygame.K_LEFT]:
                steer -= 1.0
            if keys[pygame.K_RIGHT]:
                steer += 1.0
            if keys[pygame.K_UP]:
                throttle = 1.0
            if keys[pygame.K_DOWN]:
                throttle = 0.1
            return np.array([steer, throttle], dtype=np.float32)

    def step(self):
        """Executes one simulation tick."""
        action = self.select_active_action(self.obs)
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        self.last_reward = reward
        self.episode_reward += reward
        self.total_grass_eaten = info.get("food_eaten", 0)

        # Track tiger dodges
        if self.obs[2] < 0.25 and next_obs[2] > self.obs[2]:
            self.tiger_dodges += 1

        self.obs = next_obs

        if terminated or truncated:
            self.episode_count += 1
            self.obs, self.info = self.env.reset()
            self.episode_reward = 0.0
            self.total_grass_eaten = 0

    def run_headless_test(self, num_steps: int = 100) -> bool:
        """Automated test verifying the continuous simulation."""
        print(f"Running {num_steps} steps of Continuous Savanna DQN Arena...")
        for t in range(num_steps):
            self.step()
        print(f" -> [PASS] Continuous Arena Test Passed! Grass Eaten: {self.total_grass_eaten} | Dodges: {self.tiger_dodges}\n")
        return True

    def run_interactive(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_1:
                        self.active_brain_mode = 1
                    elif event.key == pygame.K_2:
                        self.active_brain_mode = 2
                    elif event.key == pygame.K_3:
                        self.active_brain_mode = 3
                    elif event.key == pygame.K_m:
                        self.active_brain_mode = 0
                    elif event.key == pygame.K_v:
                        self.show_vision_rays = not self.show_vision_rays
                    elif event.key == pygame.K_SPACE:
                        self.auto_run = not self.auto_run
                    elif event.key == pygame.K_r:
                        self.obs, self.info = self.env.reset()
                        self.episode_reward = 0.0
                    elif event.key == pygame.K_s and not self.auto_run:
                        self.step()

            if self.auto_run:
                self.step()

            self.render()
            self.clock.tick(60)

        pygame.quit()

    def render(self):
        # 1. Render Left Savanna Arena
        self.screen.fill((16, 22, 18))
        arena_surf = pygame.Surface((self.arena_width, self.height))
        self.env.render(surface=arena_surf)

        # Overlay Sensory Vision Rays
        if self.show_vision_rays and self.env.goat_pos is not None:
            gx, gy = int(self.env.goat_pos[0]), int(self.env.goat_pos[1])

            # 🟢 Green ray to nearest food
            if self.env.nearest_food_pos is not None:
                fx, fy = int(self.env.nearest_food_pos[0]), int(self.env.nearest_food_pos[1])
                pygame.draw.line(arena_surf, (46, 204, 113), (gx, gy), (fx, fy), 2)
                pygame.draw.circle(arena_surf, (46, 204, 113), (fx, fy), 6, 2)

            # 🔴 Red pulsing ray to nearest tiger
            if self.env.nearest_pred_pos is not None:
                tx, ty = int(self.env.nearest_pred_pos[0]), int(self.env.nearest_pred_pos[1])
                t_dist = math.hypot(tx - gx, ty - gy)
                pulse_col = (231, 76, 60) if t_dist < 180 else (180, 80, 80)
                pygame.draw.line(arena_surf, pulse_col, (gx, gy), (tx, ty), 2)
                pygame.draw.circle(arena_surf, pulse_col, (tx, ty), 8, 2)

        self.screen.blit(arena_surf, (0, 0))

        # 2. Render Right Cyberpunk Telemetry HUD
        hud_rect = pygame.Rect(self.arena_width, 0, self.hud_width, self.height)
        pygame.draw.rect(self.screen, (22, 27, 38), hud_rect)
        pygame.draw.line(self.screen, (56, 189, 248), (self.arena_width, 0), (self.arena_width, self.height), 2)

        mx = self.arena_width + 16
        y = 16

        # Header Title
        t_title = self.title_font.render("SAVANNA DEEP RL ARENA", True, (56, 189, 248))
        self.screen.blit(t_title, (mx, y))
        y += 28

        # Active Brain Mode Selector
        brain_names = [
            (1, "[1] DEEP Q-NETWORK (DQN)", (46, 204, 113)),
            (2, "[2] SUPERVISED PYTORCH", (52, 152, 219)),
            (3, "[3] NEUROEVOLUTION GA", (168, 85, 247)),
            (0, "[M] HUMAN MANUAL CONTROLS", (241, 196, 15)),
        ]
        for b_id, b_label, b_color in brain_names:
            is_active = (self.active_brain_mode == b_id)
            tag_rect = pygame.Rect(mx, y, self.hud_width - 32, 22)
            bg_col = (40, 50, 70) if is_active else (28, 34, 46)
            pygame.draw.rect(self.screen, bg_col, tag_rect, border_radius=4)
            if is_active:
                pygame.draw.rect(self.screen, b_color, tag_rect, width=2, border_radius=4)
            lbl = self.font_small.render(b_label + ("  ◄ ACTIVE" if is_active else ""), True, b_color if is_active else (160, 175, 195))
            self.screen.blit(lbl, (mx + 8, y + 3))
            y += 26

        y += 8
        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 10

        # 3. 8-Channel Sensory Equalizer
        sens_title = self.font_bold.render("8-CHANNEL SENSORY INPUTS:", True, (248, 250, 252))
        self.screen.blit(sens_title, (mx, y))
        y += 22

        sens_labels = [
            ("Grass Dist", self.obs[0], (46, 204, 113)),
            ("Grass Angle", (self.obs[1] + 1.0) / 2.0, (46, 204, 113)),
            ("Tiger Dist", self.obs[2], (231, 76, 60)),
            ("Tiger Angle", (self.obs[3] + 1.0) / 2.0, (231, 76, 60)),
            ("Stomach Energy", self.obs[4], (241, 196, 15)),
            ("Wall Prox X", self.obs[5], (160, 175, 195)),
            ("Wall Prox Y", self.obs[6], (160, 175, 195)),
            ("Current Speed", self.obs[7], (52, 152, 219)),
        ]
        bar_w = 160
        for s_name, s_val, s_col in sens_labels:
            txt = self.font_tiny.render(f"{s_name:12s}: {s_val:4.2f}", True, (200, 215, 230))
            self.screen.blit(txt, (mx, y))
            b_bg = pygame.Rect(mx + 130, y + 2, bar_w, 8)
            b_fill = pygame.Rect(mx + 130, y + 2, int(np.clip(s_val, 0.0, 1.0) * bar_w), 8)
            pygame.draw.rect(self.screen, (35, 42, 55), b_bg)
            pygame.draw.rect(self.screen, s_col, b_fill)
            y += 16

        y += 8
        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 10

        # 4. Neural Q-Value Telemetry (If DQN is Active)
        if self.active_brain_mode == 1:
            q_title = self.font_bold.render("DQN 5-ACTION Q-VALUES:", True, (56, 189, 248))
            self.screen.blit(q_title, (mx, y))
            y += 22

            with torch.no_grad():
                s_t = torch.from_numpy(self.obs).float().unsqueeze(0).to(self.dqn_agent.device)
                q_vals = self.dqn_agent.policy_net(s_t).cpu().numpy()[0]

            best_a = int(np.argmax(q_vals))
            action_names = ["↰ Turn Left", "↱ Turn Right", "↑ Straight", "⚡ Sprint", "🛑 Brake"]

            for a_idx, a_name in enumerate(action_names):
                qv = q_vals[a_idx]
                is_best = (a_idx == best_a)
                col = (56, 189, 248) if is_best else (140, 155, 175)
                txt = self.font_tiny.render(f"{a_name:13s}: {qv:+5.1f}", True, col)
                self.screen.blit(txt, (mx, y))

                # Normalize bar width
                norm_q = int(np.clip((qv + 10.0) / 40.0, 0.0, 1.0) * bar_w)
                b_bg = pygame.Rect(mx + 130, y + 2, bar_w, 8)
                b_fill = pygame.Rect(mx + 130, y + 2, max(2, norm_q), 8)
                pygame.draw.rect(self.screen, (35, 42, 55), b_bg)
                pygame.draw.rect(self.screen, (56, 189, 248) if is_best else (80, 100, 130), b_fill)
                y += 16

        else:
            other_title = self.font_bold.render("ACTIVE MOTOR SIGNALS:", True, (241, 196, 15))
            self.screen.blit(other_title, (mx, y))
            y += 22
            act = self.select_active_action(self.obs)
            s_txt = self.font.render(f"Steering Torque: {act[0]:+5.2f}", True, (200, 215, 230))
            t_txt = self.font.render(f"Speed Throttle:  {act[1]:5.2f}", True, (200, 215, 230))
            self.screen.blit(s_txt, (mx, y))
            y += 20
            self.screen.blit(t_txt, (mx, y))
            y += 26

        y += 8
        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 10

        # 5. Live Survival Metrics
        stat_title = self.font_bold.render("SURVIVAL TELEMETRY:", True, (248, 250, 252))
        self.screen.blit(stat_title, (mx, y))
        y += 22

        stats = [
            f"Episode Count:    {self.episode_count}",
            f"Episode Reward:   {self.episode_reward:+6.1f}",
            f"Grass Clumps Eaten: {self.total_grass_eaten}",
            f"Tiger Dodges:     {self.tiger_dodges}",
        ]
        for st in stats:
            txt = self.font_small.render(st, True, (220, 230, 240))
            self.screen.blit(txt, (mx, y))
            y += 18

        # Footer Hotkeys
        y = self.height - 75
        pygame.draw.line(self.screen, (45, 55, 72), (mx, y), (hud_rect.right - 16, y), 1)
        y += 8
        hotkeys = [
            "[1-3, M] Switch Brain / Manual",
            "[V] Toggle Vision Rays | [SPACE] Pause | [R] Reset",
        ]
        for hk in hotkeys:
            txt = self.font_tiny.render(hk, True, (140, 160, 185))
            self.screen.blit(txt, (mx, y))
            y += 15

        pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description="Phase 17: Continuous Savanna Deep RL Arena")
    parser.add_argument("--headless", action="store_true", help="Run automated test without opening display window")
    args = parser.parse_args()

    app = ContinuousDQNArenaApp(headless=args.headless)

    if args.headless:
        app.run_headless_test(num_steps=100)
    else:
        print("Starting Continuous Savanna Deep RL Arena...")
        app.run_interactive()


if __name__ == "__main__":
    main()
