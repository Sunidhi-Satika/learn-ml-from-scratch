"""
Phase 01: Baseline Random Creatures in 2D World

Run this script to visualize random creature behavior before genomes or learning are applied.
Creatures wander randomly, deplete energy, eat food when colliding, and run from/into predators.
"""

import sys
import numpy as np
from world import SimpleWorld


def main():
    print("Initializing Phase 01 World with random agents...")
    env = SimpleWorld(width=800, height=600, num_food=30, num_predators=2)
    env.reset(seed=42)

    num_creatures = 15
    creatures = np.random.uniform(50, 550, size=(num_creatures, 2))
    velocities = np.random.uniform(-2.0, 2.0, size=(num_creatures, 2))
    energies = np.full(num_creatures, 100.0)

    # Predators move slightly faster
    predator_velocities = np.random.uniform(-2.5, 2.5, size=(2, 2))

    step_count = 0
    running = True

    try:
        while running:
            # Random slight velocity jitters simulating random movement decisions
            velocities += np.random.normal(0, 0.15, size=velocities.shape)
            velocities = np.clip(velocities, -3.0, 3.0)

            # Predators also wander
            predator_velocities += np.random.normal(0, 0.1, size=predator_velocities.shape)
            predator_velocities = np.clip(predator_velocities, -2.5, 2.5)

            # Respawn depleted energy creatures to keep simulation alive
            depleted = np.where(energies <= 0)[0]
            if len(depleted) > 0:
                for idx in depleted:
                    creatures[idx] = np.random.uniform(50, 550, size=(2,))
                    energies[idx] = 100.0

            creatures, energies, eaten = env.step(creatures, velocities, energies, predator_velocities)
            running = env.render(creatures, energies)

            step_count += 1
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
    finally:
        env.close()
        print(f"Simulation ended after {step_count} steps.")


if __name__ == "__main__":
    main()
