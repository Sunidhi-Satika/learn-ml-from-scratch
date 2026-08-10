r"""
Phase 17: Interactive Pygame Deep Q-Network (DQN) Visualizer & Policy Arena

Allows real-time visual inspection of:
- Neural Q-Network Navigation: Watch the PyTorch DQN Brain drive the goat.
- Live Real-Time 4-Way Neural Q-Value Bars on the sidebar: Q(s, UP), Q(s, RIGHT), Q(s, DOWN), Q(s, LEFT).
- Autonomous or Step-by-Step navigation (Press [SPACE] or [S]).
- Automated headless verification test via `--headless`.
"""

import os
import sys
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_15_reinforcement_learning")))
from grid_goat_mdp import GridGoatMDP
from dqn_brain import DQNGoatBrain, state_to_features
from dqn_agent import DQNAgent
from train_dqn import train_dqn


class InteractiveDQNRunnerApp:
    def __init__(self, mdp: GridGoatMDP, agent: DQNAgent, headless: bool = False):
        self.mdp = mdp
        self.agent = agent
        self.headless = headless

        self.current_pos = (0, 0)
        self.episode_reward = 0.0
        self.steps_taken = 0
        self.auto_step = True
        self.running = True

        if not self.headless:
            pygame.init()
            self.cell_size = 90
            self.sidebar_width = 260
            self.width = self.mdp.cols * self.cell_size + self.sidebar_width
            self.height = self.mdp.rows * self.cell_size
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Phase 17: Deep Q-Network (DQN) Neural Arena")
            self.font_small = pygame.font.SysFont("Segoe UI", 12)
            self.font = pygame.font.SysFont("Segoe UI", 15)
            self.font_bold = pygame.font.SysFont("Segoe UI", 17, bold=True)
            self.font_title = pygame.font.SysFont("Segoe UI", 20, bold=True)
            self.clock = pygame.time.Clock()

    def reset_goat(self):
        self.current_pos = (0, 0)
        self.episode_reward = 0.0
        self.steps_taken = 0

    def step_simulation(self) -> bool:
        """Executes one greedy step following the PyTorch Neural Q-Network."""
        curr_state = self.mdp.pos_to_state(self.current_pos)
        if self.mdp.is_terminal(curr_state):
            self.reset_goat()
            return True

        curr_feat = state_to_features(self.current_pos, self.mdp)
        action = self.agent.select_action(curr_feat, epsilon=0.0)

        transitions = self.mdp.get_transitions(curr_state, action)
        probs = [t[0] for t in transitions]
        idx = np.random.choice(len(transitions), p=probs)
        prob, next_state, reward, is_term = transitions[idx]

        self.current_pos = self.mdp.state_to_pos(next_state)
        self.episode_reward += reward
        self.steps_taken += 1

        return is_term

    def run_headless_test(self, num_episodes: int = 20) -> bool:
        """Automated test suite verifying the trained DQN neural brain."""
        print(f"Running {num_episodes} Headless DQN Neural Policy Rollouts...")
        grass_eaten = 0
        tiger_deaths = 0

        for ep in range(num_episodes):
            self.reset_goat()
            for t in range(50):
                term = self.step_simulation()
                if term:
                    if self.current_pos == self.mdp.grass_pos:
                        grass_eaten += 1
                    elif self.current_pos == self.mdp.tiger_pos:
                        tiger_deaths += 1
                    break

        print(f"Headless Test Complete: {grass_eaten}/{num_episodes} Grass Gathered | {tiger_deaths}/{num_episodes} Tiger Deaths")
        assert grass_eaten >= int(num_episodes * 0.85), "Trained DQN brain should reach grass in >85% of episodes!"
        print(" -> [PASS] DQN Neural Brain Verification Successful!\n")
        return True

    def run_interactive(self):
        last_step_time = time.time()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.auto_step = not self.auto_step
                    elif event.key == pygame.K_r:
                        self.reset_goat()
                    elif event.key == pygame.K_s:
                        self.step_simulation()

            if self.auto_step and (time.time() - last_step_time > 0.35):
                self.step_simulation()
                last_step_time = time.time()

            self.render()
            self.clock.tick(30)

        pygame.quit()

    def render(self):
        BG_COLOR = (20, 23, 33)
        GRID_BORDER = (45, 55, 72)
        SIDEBAR_BG = (28, 32, 45)
        TEXT_WHITE = (248, 250, 252)

        self.screen.fill(BG_COLOR)

        # 1. Render Grid Cells
        for r in range(self.mdp.rows):
            for c in range(self.mdp.cols):
                rect = pygame.Rect(c * self.cell_size, r * self.cell_size, self.cell_size, self.cell_size)
                pos = (r, c)

                if pos == self.mdp.grass_pos:
                    cell_color = (39, 174, 96)
                elif pos == self.mdp.tiger_pos:
                    cell_color = (192, 57, 43)
                elif self.mdp.is_obstacle(pos):
                    cell_color = (71, 85, 105)
                else:
                    cell_color = (30, 36, 50)

                pygame.draw.rect(self.screen, cell_color, rect)
                pygame.draw.rect(self.screen, GRID_BORDER, rect, 1)

                if pos == self.mdp.grass_pos:
                    txt = self.font_bold.render("GRASS +40", True, TEXT_WHITE)
                    self.screen.blit(txt, (rect.x + 6, rect.centery - 10))
                elif pos == self.mdp.tiger_pos:
                    txt = self.font_bold.render("TIGER -50", True, TEXT_WHITE)
                    self.screen.blit(txt, (rect.x + 8, rect.centery - 10))
                elif self.mdp.is_obstacle(pos):
                    txt = self.font.render("WALL", True, (200, 210, 220))
                    self.screen.blit(txt, (rect.centerx - 18, rect.centery - 10))

        # 2. Render Animated Goat Entity
        gr, gc = self.current_pos
        goat_center = (int((gc + 0.5) * self.cell_size), int((gr + 0.5) * self.cell_size))
        pygame.draw.circle(self.screen, (241, 196, 15), goat_center, 20)
        pygame.draw.circle(self.screen, (255, 255, 255), goat_center, 20, 2)
        goat_lbl = self.font_bold.render("G", True, (20, 20, 20))
        self.screen.blit(goat_lbl, (goat_center[0] - 6, goat_center[1] - 12))

        # 3. Compute Real-Time Neural Q-Values for Current State
        curr_feat = state_to_features(self.current_pos, self.mdp)
        with torch.no_grad():
            s_t = torch.from_numpy(curr_feat).unsqueeze(0).to(self.agent.device)
            raw_q = self.agent.policy_net(s_t).cpu().numpy()[0]

        best_action = int(np.argmax(raw_q))

        # 4. Render Telemetry Sidebar
        side_rect = pygame.Rect(self.mdp.cols * self.cell_size, 0, self.sidebar_width, self.height)
        pygame.draw.rect(self.screen, SIDEBAR_BG, side_rect)
        pygame.draw.line(self.screen, (60, 75, 100), (side_rect.x, 0), (side_rect.x, self.height), 2)

        margin_x = side_rect.x + 16
        y_pos = 18

        title_s = self.font_title.render("DEEP Q-NETWORK", True, (56, 189, 248))
        self.screen.blit(title_s, (margin_x, y_pos))
        y_pos += 30

        info_lines = [
            f"Goat Pos:     {self.current_pos}",
            f"Episode Rew:  {self.episode_reward:+.1f}",
            f"Steps Taken:  {self.steps_taken}",
            f"Best Action:  {GridGoatMDP.ACTION_NAMES[best_action]}",
        ]
        for line in info_lines:
            txt = self.font.render(line, True, TEXT_WHITE)
            self.screen.blit(txt, (margin_x, y_pos))
            y_pos += 22

        y_pos += 8
        pygame.draw.line(self.screen, (60, 75, 100), (margin_x, y_pos), (side_rect.right - 16, y_pos), 1)
        y_pos += 12

        # 5. Render Real-Time Neural Q-Value Bars
        q_title = self.font_bold.render("NEURAL Q-VALUES:", True, (241, 196, 15))
        self.screen.blit(q_title, (margin_x, y_pos))
        y_pos += 26

        bar_max_width = 130
        q_min, q_max = -50.0, 40.0

        for a_idx, a_name in enumerate(GridGoatMDP.ACTION_NAMES):
            q_val = raw_q[a_idx]
            norm_w = int(np.clip((q_val - 0.0) / 40.0, 0.0, 1.0) * bar_max_width)
            bar_color = (56, 189, 248) if a_idx == best_action else (100, 120, 150)

            # Label
            sym = GridGoatMDP.ACTION_SYMBOLS[a_idx]
            lbl = self.font_small.render(f"{sym} {a_name:5s}: {q_val:+5.1f}", True, TEXT_WHITE)
            self.screen.blit(lbl, (margin_x, y_pos))

            # Bar background & fill
            bar_rect_bg = pygame.Rect(margin_x + 95, y_pos + 3, bar_max_width, 10)
            bar_rect_fill = pygame.Rect(margin_x + 95, y_pos + 3, max(2, norm_w), 10)
            pygame.draw.rect(self.screen, (40, 50, 70), bar_rect_bg)
            pygame.draw.rect(self.screen, bar_color, bar_rect_fill)

            y_pos += 22

        y_pos += 12
        pygame.draw.line(self.screen, (60, 75, 100), (margin_x, y_pos), (side_rect.right - 16, y_pos), 1)
        y_pos += 14

        controls = [
            "CONTROLS:",
            "[SPACE] Auto/Pause",
            "[S]     Single Step",
            "[R]     Reset Goat",
        ]
        for line in controls:
            txt = self.font_small.render(line, True, (180, 200, 230))
            self.screen.blit(txt, (margin_x, y_pos))
            y_pos += 18

        pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description="Phase 17: Interactive Pygame DQN Visualizer")
    parser.add_argument("--headless", action="store_true", help="Run automated test suite without Pygame window")
    args = parser.parse_args()

    mdp = GridGoatMDP()
    agent = DQNAgent(state_dim=6, num_actions=4, hidden_dim=64, learning_rate=1e-3, gamma=0.95)

    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "dqn_trained_brain.pth"))
    if os.path.exists(checkpoint_path):
        agent.load_checkpoint(checkpoint_path)
    else:
        print("Training DQN agent for 400 episodes...")
        train_dqn(mdp, agent, num_episodes=400)
        agent.save_checkpoint(checkpoint_path)

    app = InteractiveDQNRunnerApp(mdp, agent, headless=args.headless)

    if args.headless:
        app.run_headless_test(num_episodes=20)
    else:
        print("Starting Interactive Pygame DQN Arena...")
        app.run_interactive()


if __name__ == "__main__":
    main()
