import math
import warnings
import numpy as np

# Suppress setuptools pkg_resources warning from pygame
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

import pygame
from creature import Creature
from predator import Predator


class WorldP2:
    """
    Phase 02 Simulation World supporting Genome-driven creatures, predatory threats,
    sensory perception rays, and live telemetry rendering.
    """

    def __init__(self, width: int = 950, height: int = 650, num_food: int = 40, num_predators: int = 2):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None

        self.food_positions = np.zeros((num_food, 2))
        self.creatures: list[Creature] = []
        self.predators: list[Predator] = []
        self.eating_radius = 12.0
        self.kill_radius = 16.0
        self.draw_vision = True

    def init_render(self):
        """Initializes the Pygame display window and fonts."""
        if self.screen is None:
            pygame.init()
            pygame.font.init()
            pygame.display.set_caption("Phase 02: Genomes, Sensory Perception & Predators")
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Segoe UI", 14, bold=True)
            self.small_font = pygame.font.SysFont("Segoe UI", 12)

    def reset(self, creatures: list[Creature], seed: int = None):
        """Initializes food, predators, and registers creature population."""
        if seed is not None:
            np.random.seed(seed)

        self.creatures = creatures
        self.food_positions = np.random.uniform(
            [35, 35], [self.width - 35, self.height - 35], size=(self.num_food, 2)
        )

        # Spawn predators on opposing edges
        self.predators = [
            Predator(
                position=np.random.uniform([50, 50], [self.width - 50, self.height - 50]),
                speed=2.5,
                vision_radius=220.0,
            )
            for _ in range(self.num_predators)
        ]

    def handle_events(self) -> bool:
        """Processes GUI events."""
        if self.screen is None:
            return True

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_v:
                    self.draw_vision = not self.draw_vision
                elif event.key == pygame.K_ESCAPE:
                    return False
        return True

    def step(self):
        """Executes one simulation tick across all agents."""
        predator_positions = np.array([p.position for p in self.predators])

        # 1. Sensory perception phase (Creatures sense food and predators)
        for c in self.creatures:
            if c.is_alive:
                c.sense(self.food_positions, predator_positions)

        # 2. Creature Action & Physics phase
        for c in self.creatures:
            if c.is_alive:
                c.act(self.width, self.height)

        # 3. Predator Hunting phase
        alive_creatures = [c for c in self.creatures if c.is_alive]
        alive_positions = (
            np.array([c.position for c in alive_creatures]) if len(alive_creatures) > 0 else np.empty((0, 2))
        )

        for p in self.predators:
            p.hunt(alive_positions, self.width, self.height)

        # 4. Food Consumption phase
        for c in self.creatures:
            if not c.is_alive:
                continue

            diffs = self.food_positions - c.position
            dists = np.linalg.norm(diffs, axis=1)
            eaten_idxs = np.where(dists <= self.eating_radius)[0]

            for f_idx in eaten_idxs:
                c.eat(food_energy_gain=40.0)
                # Respawn food piece
                self.food_positions[f_idx] = np.random.uniform(
                    [35, 35], [self.width - 35, self.height - 35]
                )

        # 5. Predator Attack phase
        for p in self.predators:
            for c in self.creatures:
                if c.is_alive:
                    dist = np.linalg.norm(p.position - c.position)
                    if dist <= self.kill_radius:
                        c.kill()
                        p.kills += 1

    def render(self):
        """Renders the simulation with high-fidelity visual aesthetics."""
        if self.screen is None:
            self.init_render()

        # Background (Dark Slate)
        self.screen.fill((20, 24, 33))

        # 1. Render Food (Vibrant glowing emerald)
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)
            pygame.draw.circle(self.screen, (39, 174, 96), (int(fx), int(fy)), 6, width=1)

        # 2. Render Creatures & Sensory Sight Lines
        for c in self.creatures:
            cx, cy = int(c.position[0]), int(c.position[1])

            if c.is_alive:
                # Sight Line to Target Food (Golden yellow)
                if c.nearest_food_pos is not None:
                    nfx, nfy = int(c.nearest_food_pos[0]), int(c.nearest_food_pos[1])
                    pygame.draw.line(self.screen, (241, 196, 15, 120), (cx, cy), (nfx, nfy), 1)

                # Evasion Warning Line to Predator (Bright Purple/Red)
                if c.nearest_predator_pos is not None:
                    npx, npy = int(c.nearest_predator_pos[0]), int(c.nearest_predator_pos[1])
                    pygame.draw.line(self.screen, (230, 80, 150, 160), (cx, cy), (npx, npy), 1)

                # Vision Circle outline
                if self.draw_vision:
                    vis_r = int(c.genome.vision_radius)
                    s = pygame.Surface((vis_r * 2, vis_r * 2), pygame.SRCALPHA)
                    pygame.draw.circle(s, (52, 152, 219, 20), (vis_r, vis_r), vis_r)
                    pygame.draw.circle(s, (52, 152, 219, 60), (vis_r, vis_r), vis_r, width=1)
                    self.screen.blit(s, (cx - vis_r, cy - vis_r))

                # Creature Body
                body_color = (52, 152, 219) if c.genome.food_attraction > 0 else (230, 126, 34)
                pygame.draw.circle(self.screen, body_color, (cx, cy), 7)
                pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), 7, width=1)

                # Heading / Nose line
                nose_len = 12
                nx = cx + int(nose_len * math.cos(c.heading))
                ny = cy + int(nose_len * math.sin(c.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (cx, cy), (nx, ny), 2)

                # Energy Bar above creature
                bar_w, bar_h = 24, 3
                bar_x = cx - bar_w // 2
                bar_y = cy - 14
                energy_pct = max(0.0, min(1.0, c.energy / c.max_energy))
                bar_color = (46, 204, 113) if energy_pct > 0.4 else (231, 76, 60)
                pygame.draw.rect(self.screen, (40, 40, 40), (bar_x, bar_y, bar_w, bar_h))
                pygame.draw.rect(self.screen, bar_color, (bar_x, bar_y, int(bar_w * energy_pct), bar_h))

                # Name Tag
                name_surf = self.small_font.render(c.name, True, (200, 210, 225))
                self.screen.blit(name_surf, (cx - name_surf.get_width() // 2, cy + 10))
            else:
                # Dead Creature (Grey skull marker)
                pygame.draw.circle(self.screen, (70, 75, 85), (cx, cy), 5)
                pygame.draw.line(self.screen, (150, 60, 60), (cx - 4, cy - 4), (cx + 4, cy + 4), 1)
                pygame.draw.line(self.screen, (150, 60, 60), (cx - 4, cy + 4), (cx + 4, cy - 4), 1)

        # 3. Render Predators (Glowing Crimson Red)
        for p in self.predators:
            px, py = int(p.position[0]), int(p.position[1])

            # Stalking Target line (Red laser)
            if p.target_creature_pos is not None:
                tcx, tcy = int(p.target_creature_pos[0]), int(p.target_creature_pos[1])
                pygame.draw.line(self.screen, (231, 76, 60, 150), (px, py), (tcx, tcy), 1)

            # Predator Body
            pygame.draw.circle(self.screen, (231, 76, 60), (px, py), 10)
            pygame.draw.circle(self.screen, (255, 200, 200), (px, py), 10, width=2)

            # Heading Arrow
            pnx = px + int(15 * math.cos(p.heading))
            pny = py + int(15 * math.sin(p.heading))
            pygame.draw.line(self.screen, (255, 255, 255), (px, py), (pnx, pny), 3)

            # Predator Label
            p_label = self.small_font.render(f"Predator ({p.kills} kills)", True, (255, 120, 120))
            self.screen.blit(p_label, (px - p_label.get_width() // 2, py + 12))

        # 4. Live HUD Overlay
        self._render_hud()

        pygame.display.flip()
        self.clock.tick(60)
        return True

    def _render_hud(self):
        """Draws top HUD with live creature stats and population summary."""
        alive_count = sum(1 for c in self.creatures if c.is_alive)
        total_eaten = sum(c.food_eaten for c in self.creatures)
        total_kills = sum(p.kills for p in self.predators)

        hud_bg = pygame.Surface((self.width, 32), pygame.SRCALPHA)
        hud_bg.fill((15, 18, 25, 220))
        self.screen.blit(hud_bg, (0, 0))

        title = self.font.render("PHASE 02: SENSORY PERCEPTION & PREDATOR EVASION", True, (241, 196, 15))
        stats = self.small_font.render(
            f"Alive: {alive_count}/{len(self.creatures)}  |  Food Eaten: {total_eaten}  |  Predator Kills: {total_kills}  |  [V] Vision  |  [ESC] Exit",
            True,
            (220, 230, 242),
        )
        self.screen.blit(title, (15, 7))
        self.screen.blit(stats, (self.width - stats.get_width() - 15, 9))

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
