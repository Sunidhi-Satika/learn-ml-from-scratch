"""
Phase 16: Interactive Pygame Q-Learning Visualizer & Policy Arena

Allows real-time visual inspection of:
- Model-Free Q-Learning Navigation: Watch the goat follow its learned Q-table.
- 4-Way Q-Value Numerical Breakdown Overlay (Press [Q])
- Greedy Policy Decision Arrows (Press [P])
- Step-by-step or autonomous navigation (Press [SPACE])
- Automated headless verification test via `--headless`
"""

import os
import sys
import time
import argparse
import numpy as np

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
from q_learning_agent import QLearningAgent
from train_q_learning import train_q_learning


class InteractiveQRunnerApp:
    def __init__(self, mdp: GridGoatMDP, agent: QLearningAgent, headless: bool = False):
        self.mdp = mdp
        self.agent = agent
        self.headless = headless

        self.current_pos = (0, 0)
        self.episode_reward = 0.0
        self.steps_taken = 0
        self.auto_step = True
        self.show_q_values = True
        self.show_policy = True
        self.running = True

        if not self.headless:
            pygame.init()
            self.cell_size = 90
            self.sidebar_width = 240
            self.width = self.mdp.cols * self.cell_size + self.sidebar_width
            self.height = self.mdp.rows * self.cell_size
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Phase 16: Tabular Q-Learning Policy & Value Arena")
            self.font_small = pygame.font.SysFont("Segoe UI", 11)
            self.font = pygame.font.SysFont("Segoe UI", 16)
            self.font_bold = pygame.font.SysFont("Segoe UI", 18, bold=True)
            self.font_title = pygame.font.SysFont("Segoe UI", 20, bold=True)
            self.clock = pygame.time.Clock()

    def reset_goat(self):
        self.current_pos = (0, 0)
        self.episode_reward = 0.0
        self.steps_taken = 0

    def step_simulation(self) -> bool:
        """Executes one greedy step following the learned Q-table."""
        curr_state = self.mdp.pos_to_state(self.current_pos)
        if self.mdp.is_terminal(curr_state):
            self.reset_goat()
            return True

        action = self.agent.select_action(curr_state, epsilon=0.0)
        transitions = self.mdp.get_transitions(curr_state, action)

        probs = [t[0] for t in transitions]
        idx = np.random.choice(len(transitions), p=probs)
        prob, next_state, reward, is_term = transitions[idx]

        self.current_pos = self.mdp.state_to_pos(next_state)
        self.episode_reward += reward
        self.steps_taken += 1

        return is_term

    def run_headless_test(self, num_episodes: int = 20) -> bool:
        """Automated test suite verifying the learned Q-table."""
        print(f"Running {num_episodes} Headless Q-Learning Policy Rollouts...")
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
        assert grass_eaten >= int(num_episodes * 0.90), "Learned Q-table should reach grass in >90% of episodes!"
        print(" -> [PASS] Q-Learning Policy Verification Successful!\n")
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
                    elif event.key == pygame.K_q:
                        self.show_q_values = not self.show_q_values
                    elif event.key == pygame.K_p:
                        self.show_policy = not self.show_policy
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
        V_learned = self.agent.get_value_function()
        policy_learned = self.agent.get_policy()

        # 1. Render Grid Cells
        for r in range(self.mdp.rows):
            for c in range(self.mdp.cols):
                rect = pygame.Rect(c * self.cell_size, r * self.cell_size, self.cell_size, self.cell_size)
                pos = (r, c)
                state = self.mdp.pos_to_state(pos)

                if pos == self.mdp.grass_pos:
                    cell_color = (39, 174, 96)
                elif pos == self.mdp.tiger_pos:
                    cell_color = (192, 57, 43)
                elif self.mdp.is_obstacle(pos):
                    cell_color = (71, 85, 105)
                else:
                    val = V_learned[state]
                    norm_val = np.clip((val - 0.0) / 40.0, 0.0, 1.0)
                    cell_color = (int(30 + 30 * norm_val), int(40 + 100 * norm_val), int(60 + 60 * norm_val))

                pygame.draw.rect(self.screen, cell_color, rect)
                pygame.draw.rect(self.screen, GRID_BORDER, rect, 1)

                # Overlay 4-Way Q-Values
                if self.show_q_values and not self.mdp.is_obstacle(pos) and not self.mdp.is_terminal(state):
                    q_vals = self.agent.q_table[state]
                    up_t = self.font_small.render(f"U:{q_vals[0]:.1f}", True, (200, 220, 240))
                    rt_t = self.font_small.render(f"R:{q_vals[1]:.1f}", True, (200, 220, 240))
                    dn_t = self.font_small.render(f"D:{q_vals[2]:.1f}", True, (200, 220, 240))
                    lt_t = self.font_small.render(f"L:{q_vals[3]:.1f}", True, (200, 220, 240))

                    self.screen.blit(up_t, (rect.centerx - 14, rect.y + 4))
                    self.screen.blit(rt_t, (rect.right - 34, rect.centery - 8))
                    self.screen.blit(dn_t, (rect.centerx - 14, rect.bottom - 18))
                    self.screen.blit(lt_t, (rect.x + 4, rect.centery - 8))

                # Overlay Policy Arrows
                if self.show_policy and not self.mdp.is_obstacle(pos) and not self.mdp.is_terminal(state):
                    act = policy_learned[state]
                    sym = GridGoatMDP.ACTION_SYMBOLS[act]
                    arrow_txt = self.font_bold.render(sym, True, (56, 189, 248))
                    self.screen.blit(arrow_txt, (rect.centerx - 6, rect.centery - 10))

                # Cell Labels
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

        # 3. Render Telemetry Sidebar
        side_rect = pygame.Rect(self.mdp.cols * self.cell_size, 0, self.sidebar_width, self.height)
        pygame.draw.rect(self.screen, SIDEBAR_BG, side_rect)
        pygame.draw.line(self.screen, (60, 75, 100), (side_rect.x, 0), (side_rect.x, self.height), 2)

        margin_x = side_rect.x + 16
        y_pos = 20

        title_s = self.font_title.render("Q-LEARNING ARENA", True, (56, 189, 248))
        self.screen.blit(title_s, (margin_x, y_pos))
        y_pos += 35

        curr_state = self.mdp.pos_to_state(self.current_pos)
        curr_val = V_learned[curr_state]
        curr_act = GridGoatMDP.ACTION_NAMES[policy_learned[curr_state]] if not self.mdp.is_terminal(curr_state) else "TERMINAL"

        lines = [
            f"Algorithm:       Q-Learning",
            f"Goat Pos:        {self.current_pos}",
            f"State Max Q:     {curr_val:+.2f}",
            f"Greedy Move:     {curr_act}",
            f"Episode Reward:  {self.episode_reward:+.1f}",
            f"Steps Taken:     {self.steps_taken}",
            "-" * 24,
            "CONTROLS:",
            "[SPACE] Auto/Pause",
            "[S]     Single Step",
            "[Q]     Toggle Q-Values",
            "[P]     Toggle Policy",
            "[R]     Reset Goat",
        ]

        for line in lines:
            txt = self.font.render(line, True, TEXT_WHITE if not line.startswith("[") else (180, 200, 230))
            self.screen.blit(txt, (margin_x, y_pos))
            y_pos += 24

        pygame.display.flip()


def main():
    parser = argparse.ArgumentParser(description="Phase 16: Interactive Pygame Q-Learning Visualizer")
    parser.add_argument("--headless", action="store_true", help="Run automated test suite without Pygame window")
    args = parser.parse_args()

    mdp = GridGoatMDP()
    agent = QLearningAgent(mdp.num_states, mdp.num_actions, learning_rate=0.15, gamma=0.95)

    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "tabular_q_table.npy"))
    if os.path.exists(checkpoint_path):
        agent.load_q_table(checkpoint_path)
    else:
        print("Training agent for 1,000 episodes...")
        train_q_learning(mdp, agent, num_episodes=1000)
        agent.save_q_table(checkpoint_path)

    app = InteractiveQRunnerApp(mdp, agent, headless=args.headless)

    if args.headless:
        app.run_headless_test(num_episodes=20)
    else:
        print("Starting Interactive Pygame Q-Learning Arena...")
        app.run_interactive()


if __name__ == "__main__":
    main()
