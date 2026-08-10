"""
Phase 02: Genome Archetype Comparison in 6D Parameter Space with Predators

Demonstrates how genome vectors [speed, turn_rate, vision, attraction, fear, efficiency]
dictate sensory prioritization between seeking food and evading active predators.
"""

import sys
import warnings
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Suppress setuptools pkg_resources warning from pygame
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

from genome import Genome
from creature import Creature
from world_p2 import WorldP2


def main():
    print("=" * 70)
    print("PHASE 02: 6D GENOME PARAMETER SPACE & PREDATOR EVASION")
    print("=" * 70)

    # 1. Instantiate Distinct Behavioral Archetypes
    # Genome format: [speed, turn_rate, vision_radius, food_attraction, predator_fear, energy_efficiency]
    archetypes = [
        # 1. The Blind Sprinter: max speed, minimum vision, low fear
        Creature(
            position=[200, 200],
            genome=Genome([1.0, 0.2, 0.0, 0.6, 0.1, 0.1]),
            name="Sprinter (Blind)",
        ),
        # 2. The Far-Sighted Scout: moderate speed, max vision, balanced fear & food attraction
        Creature(
            position=[450, 320],
            genome=Genome([0.4, 0.7, 1.0, 1.0, 0.8, 0.8]),
            name="Scout (Far-Sight)",
        ),
        # 3. The Fearless Glutton: high speed & food attraction, ZERO fear of predators
        Creature(
            position=[700, 200],
            genome=Genome([0.6, 0.6, 0.7, 1.0, 0.0, 0.6]),
            name="Glutton (Fearless)",
        ),
        # 4. The Paranoid Survivor: max vision & max fear, conservative movement
        Creature(
            position=[300, 480],
            genome=Genome([0.3, 0.8, 0.9, 0.5, 1.0, 0.9]),
            name="Survivor (Paranoid)",
        ),
        # 5. The Efficient Glider: slow speed, patient turning, high efficiency
        Creature(
            position=[600, 480],
            genome=Genome([0.1, 0.4, 0.6, 0.9, 0.6, 1.0]),
            name="Glider (Efficient)",
        ),
    ]

    # 2. Add 5 Random Genomes to explore the parameter space
    np.random.seed(42)
    for i in range(5):
        rand_genome = Genome()
        start_pos = np.random.uniform([100, 100], [850, 550])
        archetypes.append(
            Creature(position=start_pos, genome=rand_genome, name=f"Random-{i+1}")
        )

    print("\nInitial Population Genomes:")
    for c in archetypes:
        print(f" - {c.name:<20}: {c.genome}")

    world = WorldP2(width=950, height=650, num_food=45, num_predators=2)
    world.reset(creatures=archetypes, seed=123)
    world.init_render()

    step_count = 0
    running = True

    print("\nSimulation Controls:")
    print(" - [V]: Toggle sensory perception vision circles on/off.")
    print(" - [ESC] or Close window: Stop simulation and display final ranking leaderboard.\n")

    try:
        while running:
            running = world.handle_events()
            if not running:
                break

            world.step()
            world.render()
            step_count += 1

            # End if all creatures are dead
            if all(not c.is_alive for c in archetypes):
                print(f"\nAll creatures died after {step_count} steps.")
                break

    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
    finally:
        world.close()

    # 3. Print Final Performance Summary
    print("\n" + "=" * 70)
    print("PHASE 02 FINAL RESULTS (Ranking by Food Eaten, Kills Avoided & Lifespan)")
    print("=" * 70)
    sorted_creatures = sorted(
        archetypes, key=lambda c: (c.food_eaten, c.age), reverse=True
    )
    for rank, c in enumerate(sorted_creatures, 1):
        status = "ALIVE" if c.is_alive else "DEAD"
        print(
            f"{rank:2d}. {c.name:<20} | Food: {c.food_eaten:2d} | Lifespan: {c.age:4d} steps | Status: {status} | Energy: {c.energy:.1f}"
        )
        print(f"    Genome: {c.genome}")
    print("=" * 70)


if __name__ == "__main__":
    main()
