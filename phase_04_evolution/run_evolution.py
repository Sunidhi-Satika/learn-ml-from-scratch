"""
Phase 04: Evolutionary Natural Selection Simulation

Executes multi-generation evolution with descriptive lineage tracking and elite selection.
"""

import os
import sys
import argparse
import warnings
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))

from creature import Creature
from population import Population, Individual
from visualizer import EvolutionVisualizer
from fitness_functions import FitnessComposite


def run_generation_simulation(
    pop: Population,
    visualizer: EvolutionVisualizer,
    max_steps: int = 500,
    visual: bool = True,
    seed: int = 42,
    prev_stats: dict = None,
) -> dict:
    """Runs one generation of simulation, computes fitnesses, and performs natural selection."""
    np.random.seed(seed)

    # Instantiate world creatures from population individuals
    creatures = []
    for ind in pop.individuals:
        start_pos = np.random.uniform([50, 60], [visualizer.width - 50, visualizer.height - 50])
        c = Creature(position=start_pos, genome=ind.genome, name=ind.display_name)
        creatures.append(c)

    visualizer.reset_generation(creatures, seed=seed)

    last_positions = [c.position.copy() for c in creatures]
    cumulative_distances = np.zeros(len(creatures))

    running = True
    for step in range(1, max_steps + 1):
        if visual:
            running, skip_gen = visualizer.handle_events()
            if not running or skip_gen:
                break

        visualizer.step()

        # Track distances
        for i, c in enumerate(creatures):
            if c.is_alive:
                dist = np.linalg.norm(c.position - last_positions[i])
                cumulative_distances[i] += dist
                last_positions[i] = c.position.copy()

        if visual:
            visualizer.render(
                gen_num=pop.generation,
                step_num=step,
                max_steps=max_steps,
                prev_stats=prev_stats,
            )

        # Early exit if all creatures dead
        if all(not c.is_alive for c in creatures):
            break

    # Calculate fitness for each individual
    calc = FitnessComposite()
    for i, ind in enumerate(pop.individuals):
        c = creatures[i]
        metrics = {
            "food_eaten": c.food_eaten,
            "lifespan": c.age,
            "distance_traveled": cumulative_distances[i],
            "died_by_predator": not c.is_alive and c.energy <= 0.0 and c.age < max_steps,
        }
        ind.fitness = calc.calculate(metrics)
        ind.food_eaten = c.food_eaten
        ind.lifespan = c.age
        ind.died_by_predator = metrics["died_by_predator"]

    # Rank and select elites
    elites, stats = pop.rank_and_select()
    return stats, elites, running


def main():
    parser = argparse.ArgumentParser(description="Phase 04 Evolution Simulation")
    parser.add_argument("--generations", type=int, default=5, help="Number of generations to evolve")
    parser.add_argument("--pop-size", type=int, default=20, help="Population size")
    parser.add_argument("--steps", type=int, default=500, help="Simulation steps per generation")
    parser.add_argument("--headless", action="store_true", help="Run in fast headless mode without GUI")
    args = parser.parse_args()

    print("=" * 80)
    print(f"PHASE 04: NATURAL SELECTION & LINEAGE EVOLUTION (Pop: {args.pop_size})")
    print("=" * 80)

    pop = Population(size=args.pop_size, survival_rate=0.25)
    visualizer = EvolutionVisualizer(width=1000, height=700, num_food=50, num_predators=2)

    if not args.headless:
        visualizer.init_render()
        print("\nSimulation Controls:")
        print(" - [SPACE]: Fast-forward / Skip to next generation")
        print(" - [V]: Toggle visual perception circles")
        print(" - [ESC]: Stop simulation and print final lineage report\n")

    prev_stats = None
    try:
        for gen in range(args.generations):
            print(f"\n--- [GENERATION {pop.generation:02d}] ---")
            stats, elites, running = run_generation_simulation(
                pop=pop,
                visualizer=visualizer,
                max_steps=args.steps,
                visual=not args.headless,
                seed=100 + gen * 31,
                prev_stats=prev_stats,
            )
            prev_stats = stats

            print(
                f"  Best Fitness: {stats['best_fitness']:6.1f} | Avg: {stats['avg_fitness']:5.1f} | Worst: {stats['worst_fitness']:5.1f}"
            )
            print(f"  Champion: {stats['best_individual']}")
            print(f"  Surviving Lineages ({len(elites)}): {', '.join(e.display_name for e in elites)}")

            if not running and not args.headless:
                print("\nUser requested exit.")
                break

            if gen < args.generations - 1:
                pop.create_next_generation(elites)

    except KeyboardInterrupt:
        print("\nEvolution paused by user.")
    finally:
        visualizer.close()

    # Final Summary
    print("\n" + "=" * 80)
    print("📈 MULTI-GENERATION EVOLUTIONARY SUMMARY")
    print("=" * 80)
    print(f"{'Gen':<4} | {'Best Fitness':<14} | {'Avg Fitness':<13} | {'Dominant Champion Lineage'}")
    print("-" * 80)
    for h in pop.history:
        print(
            f"{h['generation']:<4} | {h['best_fitness']:<14.2f} | {h['avg_fitness']:<13.2f} | {h['best_individual']}"
        )
    print("=" * 80)
    print("💡 OBSERVATION ON PURE SELECTION:")
    print("  Notice how average fitness rises as inferior genomes are purged, but without")
    print("  stochastic variation (Mutation & Crossover in Phase 05), the population")
    print("  eventually converges to exact clones of the single best initial founder.")
    print("=" * 80)


if __name__ == "__main__":
    main()
