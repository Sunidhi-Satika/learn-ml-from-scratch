"""
Phase 08: Neuroevolution Evolutionary World Simulation

Features a Click-to-Inspect Live Brain HUD:
Click any goat in the field to see its 90-knob neural network firing live in the side panel!
"""

import math
import warnings
from typing import List, Tuple
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))

from neural_creature import NeuralCreature
from predator import Predator
from neural_net import NeuralNet


class NeuroWorldSim:
    """
    Renders multi-agent neuroevolution in Pygame with a real-time Click-to-Inspect Brain HUD.
    """

    def __init__(self, width: int = 1250, height: int = 720, num_food: int = 50, num_predators: int = 2):
        self.width = width
        self.height = height
        self.arena_width = 850
        self.hud_width = width - self.arena_width
        self.num_food = num_food
        self.num_predators = num_predators

        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None
        self.title_font = None
        self.tiny_font = None

        self.food_positions = np.zeros((num_food, 2))
        self.creatures: List[NeuralCreature] = []
        self.predators: List[Predator] = []
        self.selected_creature_idx = 0
        self.draw_vision = False

        self.eating_radius = 12.0
        self.kill_radius = 16.0

    def init_render(self):
        if self.screen is None:
            pygame.init()
            pygame.font.init()
            pygame.display.set_caption("Phase 08: Neuroevolution & Emergent Brains (Click any goat to inspect)")
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()
            self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
            self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
            self.small_font = pygame.font.SysFont("Segoe UI", 11)
            self.tiny_font = pygame.font.SysFont("Segoe UI", 10)

    def reset_generation(self, creatures: List[NeuralCreature], seed: int = None):
        if seed is not None:
            np.random.seed(seed)

        self.creatures = creatures
        self.selected_creature_idx = 0
        self.food_positions = np.random.uniform(
            [40, 50], [self.arena_width - 40, self.height - 40], size=(self.num_food, 2)
        )
        # Spawn Predators with Safe Distance Guarantee (No Spawn Killing)
        self.predators = []
        min_safe_dist = 220.0
        center_pos = np.array([self.arena_width / 2.0, self.height / 2.0])
        for _ in range(self.num_predators):
            p_pos = None
            for _attempt in range(100):
                candidate = np.random.uniform([50, 50], [self.arena_width - 50, self.height - 50])
                if np.linalg.norm(candidate - center_pos) >= min_safe_dist:
                    p_pos = candidate
                    break
            if p_pos is None:
                p_pos = np.array([50.0, 50.0])
            self.predators.append(Predator(position=p_pos, speed=2.5, vision_radius=220.0))

    def handle_events(self) -> Tuple[bool, bool]:
        """Returns (running, skip_generation_flag)."""
        if self.screen is None:
            return True, False

        skip_gen = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_v:
                    self.draw_vision = not self.draw_vision
                elif event.key == pygame.K_SPACE:
                    skip_gen = True
                elif event.key == pygame.K_ESCAPE:
                    return False, False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mpos = np.array(pygame.mouse.get_pos(), dtype=np.float64)
                    if mpos[0] < self.arena_width:
                        # Click on a goat to select it
                        for idx, c in enumerate(self.creatures):
                            if c.is_alive and np.linalg.norm(mpos - c.position) < 25:
                                self.selected_creature_idx = idx
                                break

        return True, skip_gen

    def step(self):
        predator_positions = np.array([p.position for p in self.predators])

        # 1. Sense & Act
        for c in self.creatures:
            if c.is_alive:
                c.sense(self.food_positions, predator_positions, self.arena_width, self.height)
                c.act(self.arena_width, self.height)

        # 2. Predators Hunt
        alive_c = [c for c in self.creatures if c.is_alive]
        alive_pos = np.array([c.position for c in alive_c]) if len(alive_c) > 0 else np.empty((0, 2))
        for p in self.predators:
            p.hunt(alive_pos, self.arena_width, self.height)

        # 3. Eating Food
        for c in self.creatures:
            if not c.is_alive:
                continue
            dists = np.linalg.norm(self.food_positions - c.position, axis=1)
            eaten = np.where(dists <= self.eating_radius)[0]
            for f_idx in eaten:
                c.eat(food_energy_gain=40.0)
                self.food_positions[f_idx] = np.random.uniform(
                    [40, 50], [self.arena_width - 40, self.height - 40]
                )

        # 4. Predator Kills
        for p in self.predators:
            for c in self.creatures:
                if c.is_alive and np.linalg.norm(p.position - c.position) <= self.kill_radius:
                    c.kill()
                    p.kills += 1

        # Keep selected index on an alive creature if possible
        if not self.creatures[self.selected_creature_idx].is_alive and len(alive_c) > 0:
            for idx, c in enumerate(self.creatures):
                if c.is_alive:
                    self.selected_creature_idx = idx
                    break

    def render(self, gen_num: int, step_num: int, max_steps: int, prev_stats: dict = None):
        if self.screen is None:
            self.init_render()

        self.screen.fill((16, 20, 28))

        # 1. Render Left Arena
        self._render_arena()

        # Divider Line
        pygame.draw.line(self.screen, (45, 55, 72), (self.arena_width, 0), (self.arena_width, self.height), 2)

        # 2. Render Right Side-Panel (Selected Goat's Live Brain HUD)
        self._render_brain_hud()

        # 3. Top Banner
        self._render_top_banner(gen_num, step_num, max_steps, prev_stats)

        pygame.display.flip()
        self.clock.tick(60)
        return True

    def _render_arena(self):
        # Grass (Emerald)
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # Goats
        for idx, c in enumerate(self.creatures):
            cx, cy = int(c.position[0]), int(c.position[1])

            if c.is_alive:
                is_selected = (idx == self.selected_creature_idx)

                # Selected Halo
                if is_selected:
                    pygame.draw.circle(self.screen, (241, 196, 15), (cx, cy), 13, width=2)
                    # Sight lines for selected creature
                    if c.nearest_food_pos is not None:
                        pygame.draw.line(self.screen, (241, 196, 15, 180), (cx, cy), c.nearest_food_pos, 1)
                    if c.nearest_predator_pos is not None:
                        pygame.draw.line(self.screen, (231, 76, 60, 180), (cx, cy), c.nearest_predator_pos, 1)

                body_col = (52, 152, 219) if c.food_eaten > 0 else (130, 170, 210)
                pygame.draw.circle(self.screen, body_col, (cx, cy), 6)
                pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 6, width=1)

                # Heading line
                nx = cx + int(11 * math.cos(c.heading))
                ny = cy + int(11 * math.sin(c.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (cx, cy), (nx, ny), 1)

                # Energy Bar
                energy_pct = max(0.0, min(1.0, c.energy / c.max_energy))
                bar_col = (46, 204, 113) if energy_pct > 0.3 else (231, 76, 60)
                pygame.draw.rect(self.screen, (30, 30, 30), (cx - 10, cy - 10, 20, 3))
                pygame.draw.rect(self.screen, bar_col, (cx - 10, cy - 10, int(20 * energy_pct), 3))
            else:
                pygame.draw.circle(self.screen, (55, 60, 70), (cx, cy), 4)

        # Predators (Tigers)
        for p in self.predators:
            px, py = int(p.position[0]), int(p.position[1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 9, width=2)
            pnx = px + int(14 * math.cos(p.heading))
            pny = py + int(14 * math.sin(p.heading))
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (pnx, pny), 2)

    def _render_brain_hud(self):
        """Draws the selected goat's 90-knob neural network firing live."""
        if len(self.creatures) == 0:
            return

        c = self.creatures[self.selected_creature_idx]
        brain = c.brain
        hud_x = self.arena_width + 15

        # Header
        t = self.title_font.render("LIVE BRAIN INSPECTOR", True, (241, 196, 15))
        self.screen.blit(t, (hud_x, 50))

        status = "ALIVE" if c.is_alive else "DEAD"
        stat_color = (46, 204, 113) if c.is_alive else (231, 76, 60)
        c_info = self.small_font.render(f"{c.name} | Status: {status}", True, stat_color)
        self.screen.blit(c_info, (hud_x, 75))

        metrics_str = f"Grass: {c.food_eaten} | Energy: {c.energy:.1f} | Age: {c.age} steps"
        self.screen.blit(self.tiny_font.render(metrics_str, True, (200, 215, 235)), (hud_x, 95))

        # Node Coordinates
        in_x = self.arena_width + 85
        hid_x = self.arena_width + 215
        out_x = self.arena_width + 335

        in_ys = [140 + i * 45 for i in range(8)]
        hid_ys = [140 + i * 45 for i in range(8)]
        out_ys = [240, 360]

        # Synaptic Wires W1 (Input -> Hidden)
        for i in range(8):
            for h in range(8):
                w_val = brain.w1[h, i]
                if abs(w_val) > 0.15:
                    col = (52, 152, 219) if w_val > 0 else (231, 76, 60)
                    pygame.draw.line(self.screen, col, (in_x, in_ys[i]), (hid_x, hid_ys[h]), 1)

        # Synaptic Wires W2 (Hidden -> Output)
        for h in range(8):
            for o in range(2):
                w_val = brain.w2[o, h]
                if abs(w_val) > 0.15:
                    col = (52, 152, 219) if w_val > 0 else (231, 76, 60)
                    pygame.draw.line(self.screen, col, (hid_x, hid_ys[h]), (out_x, out_ys[o]), 1)

        # Input Nodes
        for i in range(8):
            val = c.current_obs[i]
            glow = max(0.0, min(1.0, (val + 1.0) / 2.0 if i in [1, 3] else val))
            node_col = (int(40 + glow * 180), int(140 + glow * 100), int(200 + glow * 55))
            pygame.draw.circle(self.screen, node_col, (in_x, in_ys[i]), 10)
            pygame.draw.circle(self.screen, (255, 255, 255), (in_x, in_ys[i]), 10, width=1)
            # Label
            lbl = self.tiny_font.render(NeuralNet.INPUT_LABELS[i].split(" ")[0], True, (180, 200, 225))
            self.screen.blit(lbl, (in_x - lbl.get_width() - 8, in_ys[i] - 6))

        # Hidden Nodes (ReLU)
        for h in range(8):
            act = brain.last_hidden[h]
            glow = min(1.0, act / 2.5)
            node_col = (int(30 + glow * 30), int(50 + glow * 200), int(80 + glow * 60))
            pygame.draw.circle(self.screen, node_col, (hid_x, hid_ys[h]), 11)
            pygame.draw.circle(self.screen, (200, 230, 200), (hid_x, hid_ys[h]), 11, width=1)
            h_lbl = self.tiny_font.render(f"H{h}", True, (210, 230, 210))
            self.screen.blit(h_lbl, (hid_x - 7, hid_ys[h] - 5))

        # Output Nodes (Steer & Throttle)
        steer_val = float(c.current_action[0])
        throttle_val = float(c.current_action[1])

        pygame.draw.circle(self.screen, (241, 196, 15), (out_x, out_ys[0]), 12)
        self.screen.blit(self.tiny_font.render("Steer", True, (241, 196, 15)), (out_x + 16, out_ys[0] - 6))

        pygame.draw.circle(self.screen, (46, 204, 113), (out_x, out_ys[1]), 12)
        self.screen.blit(self.tiny_font.render("Throttle", True, (46, 204, 113)), (out_x + 16, out_ys[1] - 6))

        # Bottom Motor Gauges Box
        y_bot = self.height - 180
        pygame.draw.rect(self.screen, (22, 27, 38), (hud_x, y_bot, self.hud_width - 30, 160), border_radius=6)
        self.screen.blit(self.font.render("Selected Actions:", True, (241, 196, 15)), (hud_x + 12, y_bot + 10))

        # Steering Gauge
        s_text = "◀ LEFT" if steer_val < -0.1 else ("RIGHT ▶" if steer_val > 0.1 else "STRAIGHT")
        self.screen.blit(self.small_font.render(f"Steer: {s_text} ({steer_val:+.2f})", True, (220, 230, 245)), (hud_x + 12, y_bot + 35))
        bar_w = 160
        bar_x = hud_x + 12
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, y_bot + 55, bar_w, 10), border_radius=3)
        needle_x = bar_x + int((steer_val + 1.0) / 2.0 * bar_w)
        pygame.draw.circle(self.screen, (241, 196, 15), (needle_x, y_bot + 60), 6)

        # Throttle Gauge
        self.screen.blit(self.small_font.render(f"Throttle: {throttle_val * 100:.0f}%", True, (46, 204, 113)), (hud_x + 12, y_bot + 80))
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, y_bot + 100, bar_w, 10), border_radius=3)
        pygame.draw.rect(self.screen, (46, 204, 113), (bar_x, y_bot + 100, int(throttle_val * bar_w), 10), border_radius=3)

        self.screen.blit(self.tiny_font.render("Click on any goat to switch focus!", True, (150, 170, 200)), (hud_x + 12, y_bot + 130))

    def _render_top_banner(self, gen_num: int, step_num: int, max_steps: int, prev_stats: dict):
        hud_bg = pygame.Surface((self.width, 38), pygame.SRCALPHA)
        hud_bg.fill((10, 12, 18, 240))
        self.screen.blit(hud_bg, (0, 0))

        title = self.title_font.render(f"PHASE 08: NEUROEVOLUTION | GENERATION {gen_num:02d}", True, (241, 196, 15))
        self.screen.blit(title, (15, 8))

        alive_c = sum(1 for c in self.creatures if c.is_alive)
        total_food = sum(c.food_eaten for c in self.creatures)
        info = self.small_font.render(f"Step: {step_num}/{max_steps} | Alive: {alive_c}/{len(self.creatures)} | Total Grass: {total_food} | [SPACE] Next Gen | [ESC] Exit", True, (220, 230, 245))
        self.screen.blit(info, (380, 11))

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
