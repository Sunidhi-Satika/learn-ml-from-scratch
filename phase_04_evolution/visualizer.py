"""
Phase 04: Evolutionary Generation Visualizer & Telemetry

Renders multi-generation population simulations in Pygame with live fitness tracking,
lineage banners, and survivor highlights.
"""

import math
import warnings
from typing import Tuple, List, Dict
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))

from creature import Creature
from predator import Predator


class EvolutionVisualizer:
    """
    Renders generation-over-generation evolutionary simulations.
    """

    def __init__(self, width: int = 1000, height: int = 700, num_food: int = 50, num_predators: int = 2):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None
        self.title_font = None

        self.food_positions = np.zeros((num_food, 2))
        self.creatures: list[Creature] = []
        self.predators: list[Predator] = []
        self.draw_vision = False
        self.eating_radius = 12.0
        self.kill_radius = 16.0

    def init_render(self):
        if self.screen is None:
            pygame.init()
            pygame.font.init()
            pygame.display.set_caption("Phase 04: Population Dynamics & Natural Selection")
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()
            self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
            self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
            self.small_font = pygame.font.SysFont("Segoe UI", 11)

    def reset_generation(self, creatures: list[Creature], seed: int = None):
        if seed is not None:
            np.random.seed(seed)

        self.creatures = creatures
        self.food_positions = np.random.uniform(
            [40, 50], [self.width - 40, self.height - 40], size=(self.num_food, 2)
        )
        self.predators = [
            Predator(
                position=np.random.uniform([50, 50], [self.width - 50, self.height - 50]),
                speed=2.5,
                vision_radius=220.0,
            )
            for _ in range(self.num_predators)
        ]

    def handle_events(self) -> Tuple[bool, bool]:
        """
        Returns (running, skip_generation_flag)
        """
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
        return True, skip_gen

    def step(self):
        predator_positions = np.array([p.position for p in self.predators])

        for c in self.creatures:
            if c.is_alive:
                c.sense(self.food_positions, predator_positions)
                c.act(self.width, self.height)

        alive_creatures = [c for c in self.creatures if c.is_alive]
        alive_positions = (
            np.array([c.position for c in alive_creatures]) if len(alive_creatures) > 0 else np.empty((0, 2))
        )

        for p in self.predators:
            p.hunt(alive_positions, self.width, self.height)

        # Feeding
        for c in self.creatures:
            if not c.is_alive:
                continue
            dists = np.linalg.norm(self.food_positions - c.position, axis=1)
            eaten = np.where(dists <= self.eating_radius)[0]
            for f_idx in eaten:
                c.eat(food_energy_gain=40.0)
                self.food_positions[f_idx] = np.random.uniform(
                    [40, 50], [self.width - 40, self.height - 40]
                )

        # Predator kills
        for p in self.predators:
            for c in self.creatures:
                if c.is_alive:
                    if np.linalg.norm(p.position - c.position) <= self.kill_radius:
                        c.kill()
                        p.kills += 1

    def render(self, gen_num: int, step_num: int, max_steps: int, prev_stats: dict = None):
        if self.screen is None:
            self.init_render()

        self.screen.fill((18, 22, 30))

        # Food
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # Creatures
        for c in self.creatures:
            cx, cy = int(c.position[0]), int(c.position[1])

            if c.is_alive:
                if self.draw_vision:
                    vis_r = int(c.genome.vision_radius)
                    s = pygame.Surface((vis_r * 2, vis_r * 2), pygame.SRCALPHA)
                    pygame.draw.circle(s, (52, 152, 219, 20), (vis_r, vis_r), vis_r)
                    self.screen.blit(s, (cx - vis_r, cy - vis_r))

                body_col = (52, 152, 219) if c.food_eaten > 0 else (120, 160, 200)
                pygame.draw.circle(self.screen, body_col, (cx, cy), 6)
                pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 6, width=1)

                # Heading line
                nx = cx + int(10 * math.cos(c.heading))
                ny = cy + int(10 * math.sin(c.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (cx, cy), (nx, ny), 1)

                # Energy Bar
                energy_pct = max(0.0, min(1.0, c.energy / c.max_energy))
                bar_col = (46, 204, 113) if energy_pct > 0.3 else (231, 76, 60)
                pygame.draw.rect(self.screen, (30, 30, 30), (cx - 12, cy - 11, 24, 3))
                pygame.draw.rect(self.screen, bar_col, (cx - 12, cy - 11, int(24 * energy_pct), 3))

                # Name Tag
                name_surf = self.small_font.render(c.name, True, (210, 220, 235))
                self.screen.blit(name_surf, (cx - name_surf.get_width() // 2, cy + 8))
            else:
                pygame.draw.circle(self.screen, (55, 60, 70), (cx, cy), 4)

        # Predators
        for p in self.predators:
            px, py = int(p.position[0]), int(p.position[1])
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 9)
            pygame.draw.circle(self.screen, (255, 180, 180), (px, py), 9, width=2)
            pnx = px + int(14 * math.cos(p.heading))
            pny = py + int(14 * math.sin(p.heading))
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (pnx, pny), 2)

        # Top HUD Banner
        self._render_hud(gen_num, step_num, max_steps, prev_stats)

        pygame.display.flip()
        self.clock.tick(60)
        return True

    def _render_hud(self, gen_num: int, step_num: int, max_steps: int, prev_stats: dict):
        alive_count = sum(1 for c in self.creatures if c.is_alive)
        total_food = sum(c.food_eaten for c in self.creatures)

        hud_bg = pygame.Surface((self.width, 42), pygame.SRCALPHA)
        hud_bg.fill((12, 15, 22, 235))
        self.screen.blit(hud_bg, (0, 0))

        title = self.title_font.render(f"GENERATION {gen_num:02d}", True, (241, 196, 15))
        self.screen.blit(title, (15, 10))

        info_str = f"Step: {step_num}/{max_steps} | Alive: {alive_count}/{len(self.creatures)} | Food: {total_food} | [SPACE] Next Gen | [V] Vision"
        info_surf = self.small_font.render(info_str, True, (220, 230, 240))
        self.screen.blit(info_surf, (180, 14))

        if prev_stats:
            prev_str = f"Prev Best: {prev_stats['best_fitness']:.1f} ({prev_stats['best_individual']}) | Prev Avg: {prev_stats['avg_fitness']:.1f}"
            prev_surf = self.small_font.render(prev_str, True, (46, 204, 113))
            self.screen.blit(prev_surf, (self.width - prev_surf.get_width() - 15, 14))

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
