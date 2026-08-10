import numpy as np
import pygame


class SimpleWorld:
    """
    Phase 01: 2D Simulation Environment for Autonomous Agents.

    Manages:
    - Bounded 2D area (width x height)
    - Food resource distribution and respawning
    - Predator agents
    - Prey/creature energy depletion, boundary collisions, and feeding mechanics
    - Pygame rendering
    """

    def __init__(self, width: int = 800, height: int = 600, num_food: int = 25, num_predators: int = 2):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.screen = None
        self.clock = None
        self.food_positions = None
        self.predator_positions = None

    def reset(self, seed: int = None):
        """Resets the environment state, food positions, and predator positions."""
        if seed is not None:
            np.random.seed(seed)

        self.food_positions = np.random.uniform(
            [20, 20], [self.width - 20, self.height - 20], size=(self.num_food, 2)
        )
        self.predator_positions = np.random.uniform(
            [20, 20], [self.width - 20, self.height - 20], size=(self.num_predators, 2)
        )
        return self.food_positions, self.predator_positions

    def step(self, creature_positions, creature_velocities, creature_energies, predator_velocities):
        """
        Executes one discrete simulation time step.

        Args:
            creature_positions (np.ndarray): Shape (N, 2)
            creature_velocities (np.ndarray): Shape (N, 2)
            creature_energies (np.ndarray): Shape (N,)
            predator_velocities (np.ndarray): Shape (P, 2)

        Returns:
            creature_positions, creature_energies, food_eaten_count
        """
        # 1. Update creature positions & energy decay
        creature_positions += creature_velocities
        creature_energies -= 0.15

        # Boundary collision (bounce)
        hit_x = (creature_positions[:, 0] <= 0) | (creature_positions[:, 0] >= self.width)
        hit_y = (creature_positions[:, 1] <= 0) | (creature_positions[:, 1] >= self.height)
        creature_velocities[hit_x, 0] *= -1
        creature_velocities[hit_y, 1] *= -1

        creature_positions[:, 0] = np.clip(creature_positions[:, 0], 0, self.width)
        creature_positions[:, 1] = np.clip(creature_positions[:, 1], 0, self.height)

        # 2. Update predator positions & boundary bounce
        self.predator_positions += predator_velocities
        p_hit_x = (self.predator_positions[:, 0] <= 0) | (self.predator_positions[:, 0] >= self.width)
        p_hit_y = (self.predator_positions[:, 1] <= 0) | (self.predator_positions[:, 1] >= self.height)
        predator_velocities[p_hit_x, 0] *= -1
        predator_velocities[p_hit_y, 1] *= -1

        self.predator_positions[:, 0] = np.clip(self.predator_positions[:, 0], 0, self.width)
        self.predator_positions[:, 1] = np.clip(self.predator_positions[:, 1], 0, self.height)

        # 3. Food Consumption
        eating_radius = 12.0
        total_eaten = 0
        for i, pos in enumerate(creature_positions):
            if creature_energies[i] <= 0:
                continue  # Dead creatures can't eat

            distances = np.linalg.norm(self.food_positions - pos, axis=1)
            eaten_indices = np.where(distances < eating_radius)[0]

            if len(eaten_indices) > 0:
                creature_energies[i] += 25.0 * len(eaten_indices)
                total_eaten += len(eaten_indices)
                for idx in eaten_indices:
                    self.food_positions[idx] = np.random.uniform(
                        [20, 20], [self.width - 20, self.height - 20]
                    )

        # 4. Predator Attacks
        kill_radius = 16.0
        for p_pos in self.predator_positions:
            distances = np.linalg.norm(creature_positions - p_pos, axis=1)
            killed_indices = np.where(distances < kill_radius)[0]

            if len(killed_indices) > 0:
                for idx in killed_indices:
                    # Respawn killed creature at new location with fresh energy for continuous baseline run
                    creature_positions[idx] = np.random.uniform(
                        [20, 20], [self.width - 20, self.height - 20]
                    )
                    creature_energies[idx] = 100.0

        return creature_positions, creature_energies, total_eaten

    def render(self, creature_positions, creature_energies=None):
        """Renders the current world state using Pygame."""
        if self.screen is None:
            pygame.init()
            pygame.display.set_caption("Phase 01: 2D Simulation World (Evolving Intelligence)")
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self.screen = None
                return False

        # Background
        self.screen.fill((25, 28, 36))

        # Render Food (Bright Green)
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (46, 204, 113), (int(fx), int(fy)), 4)

        # Render Creatures (Blue / Light Blue based on energy)
        for i, (cx, cy) in enumerate(creature_positions):
            energy = creature_energies[i] if creature_energies is not None else 100.0
            if energy > 0:
                color = (52, 152, 219)
                pygame.draw.circle(self.screen, color, (int(cx), int(cy)), 6)
            else:
                # Dead / depleted energy (Dim gray)
                pygame.draw.circle(self.screen, (100, 100, 100), (int(cx), int(cy)), 4)

        # Render Predators (Red)
        for px, py in self.predator_positions:
            pygame.draw.circle(self.screen, (231, 76, 60), (int(px), int(py)), 10)
            pygame.draw.circle(self.screen, (192, 57, 43), (int(px), int(py)), 10, width=2)

        pygame.display.flip()
        self.clock.tick(60)
        return True

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
