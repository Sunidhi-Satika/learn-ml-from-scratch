import pygame
import numpy as np

class SimpleWorld:
    def __init__(self, width=800, height=600, num_food=20, num_predators=1):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.screen = None  
        self.clock = None

    def reset(self):
        # Spawn food
        self.food_positions = np.random.uniform(
            [0, 0], [self.width, self.height], size=(self.num_food, 2)
        )
        # Spawn predators
        self.predator_positions = np.random.uniform(
            [0, 0], [self.width, self.height], size=(self.num_predators, 2)
        )
        return self.food_positions, self.predator_positions

    def step(self, creature_positions, creature_velocities, creature_energies, predator_velocities):
        # 1. Update prey positions and energy
        creature_positions += creature_velocities
        creature_energies -= 0.2 

        hit_x = (creature_positions[:, 0] <= 0) | (creature_positions[:, 0] >= self.width)
        hit_y = (creature_positions[:, 1] <= 0) | (creature_positions[:, 1] >= self.height)
        creature_velocities[hit_x, 0] *= -1
        creature_velocities[hit_y, 1] *= -1
        
        creature_positions[:, 0] = np.clip(creature_positions[:, 0], 0, self.width)
        creature_positions[:, 1] = np.clip(creature_positions[:, 1], 0, self.height)

        # 2. Update predator positions
        self.predator_positions += predator_velocities

        p_hit_x = (self.predator_positions[:, 0] <= 0) | (self.predator_positions[:, 0] >= self.width)
        p_hit_y = (self.predator_positions[:, 1] <= 0) | (self.predator_positions[:, 1] >= self.height)
        predator_velocities[p_hit_x, 0] *= -1
        predator_velocities[p_hit_y, 1] *= -1

        self.predator_positions[:, 0] = np.clip(self.predator_positions[:, 0], 0, self.width)
        self.predator_positions[:, 1] = np.clip(self.predator_positions[:, 1], 0, self.height)

        # 3. Eat Food
        eating_radius = 10.0
        for i, pos in enumerate(creature_positions):
            distances = np.linalg.norm(self.food_positions - pos, axis=1)
            eaten_indices = np.where(distances < eating_radius)[0]
            
            if len(eaten_indices) > 0:
                creature_energies[i] += 20.0 * len(eaten_indices)
                for idx in eaten_indices:
                    self.food_positions[idx] = np.random.uniform([0, 0], [self.width, self.height])

        # 4. Predator attacks Creatures
        kill_radius = 15.0
        for p_pos in self.predator_positions:
            # Distance from this predator to all creatures
            distances = np.linalg.norm(creature_positions - p_pos, axis=1)
            killed_indices = np.where(distances < kill_radius)[0]
            
            if len(killed_indices) > 0:
                for idx in killed_indices:
                    # Creature dies: respawn it instantly to keep the array size intact
                    creature_positions[idx] = np.random.uniform([0, 0], [self.width, self.height])
                    creature_energies[idx] = 100.0 

        return creature_positions, creature_energies

    def render(self, creature_positions):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return False # Signal to break the loop

        self.screen.fill((30, 30, 30))

        # Draw Food (Green)
        for fx, fy in self.food_positions:
            pygame.draw.circle(self.screen, (0, 255, 120), (int(fx), int(fy)), 4)

        # Draw Creatures (Blue)
        for cx, cy in creature_positions:
            pygame.draw.circle(self.screen, (0, 150, 255), (int(cx), int(cy)), 6)

        # Draw Predators (Red)
        for px, py in self.predator_positions:
            pygame.draw.circle(self.screen, (255, 50, 50), (int(px), int(py)), 10)

        pygame.display.flip()
        self.clock.tick(60)
        return True

env = SimpleWorld(num_predators=2) # Let's drop in 2 predators

# Prey setup
creatures = np.random.uniform(0, 600, size=(10, 2))  
velocities = np.random.uniform(-2, 2, size=(10, 2)) 
energies = np.full(10, 100.0)

# Predator setup
env.reset()
# Give predators slightly faster max velocity so they are an actual threat
predator_velocities = np.random.uniform(-2.5, 2.5, size=(2, 2)) 

running = True
while running:
    creatures, energies = env.step(creatures, velocities, energies, predator_velocities)
    running = env.render(creatures)
