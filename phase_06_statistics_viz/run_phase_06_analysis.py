"""
Phase 06: Full Statistical & Trait Evolution Analysis Pipeline

Runs multi-generation experiments, tracks gene trajectories, and automatically
generates publication-grade Matplotlib charts into the `plots/` directory.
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
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_04_evolution")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_05_crossover_mutation")))

from creature import Creature
from ga_population import GAPopulation
from visualizer import EvolutionVisualizer
from fitness_functions import FitnessComposite
from metrics_tracker import MetricsTracker
from plotter import (
    plot_fitness_convergence,
    plot_trait_evolution,
    plot_genetic_diversity,
    plot_multiseed_comparison,
)


def run_evolution_with_tracking(
    generations: int = 10,
    pop_size: int = 24,
    seed: int = 42,
    run_label: str = "Run-1",
    visualizer: EvolutionVisualizer = None,
) -> MetricsTracker:
    tracker = MetricsTracker(run_label=run_label, seed=seed)
    
    np.random.seed(seed)
    pop = GAPopulation(
        size=pop_size,
        elitism_count=2,
        crossover_prob=0.85,
        mutation_rate=0.15,
        mutation_strength=0.12,
    )

    if visualizer is None:
        visualizer = EvolutionVisualizer(width=1000, height=700, num_food=50, num_predators=2)

    calc = FitnessComposite()

    for gen in range(generations):
        # 1. Spawn creatures
        creatures = []
        for ind in pop.individuals:
            start_pos = np.random.uniform([50, 60], [visualizer.width - 50, visualizer.height - 50])
            c = Creature(position=start_pos, genome=ind.genome, name=ind.display_name)
            creatures.append(c)

        visualizer.reset_generation(creatures, seed=seed + gen * 41)

        last_positions = [c.position.copy() for c in creatures]
        cumulative_distances = np.zeros(len(creatures))

        # 2. Simulation steps
        for step in range(500):
            visualizer.step()
            for i, c in enumerate(creatures):
                if c.is_alive:
                    dist = np.linalg.norm(c.position - last_positions[i])
                    cumulative_distances[i] += dist
                    last_positions[i] = c.position.copy()

            if all(not c.is_alive for c in creatures):
                break

        # 3. Fitness assignment
        for i, ind in enumerate(pop.individuals):
            c = creatures[i]
            metrics = {
                "food_eaten": c.food_eaten,
                "lifespan": c.age,
                "distance_traveled": cumulative_distances[i],
                "died_by_predator": not c.is_alive and c.energy <= 0.0 and c.age < 500,
            }
            ind.fitness = calc.calculate(metrics)

        # 4. Record statistics BEFORE evolving
        pop.individuals.sort(key=lambda ind: ind.fitness, reverse=True)
        tracker.record_generation(pop)

        # 5. Evolve
        if gen < generations - 1:
            pop.evolve_next_generation()

    return tracker


def main():
    parser = argparse.ArgumentParser(description="Phase 06 Full Statistical Analysis")
    parser.add_argument("--generations", type=int, default=10, help="Generations to simulate")
    parser.add_argument("--pop-size", type=int, default=24, help="Population size")
    args = parser.parse_args()

    print("=" * 80)
    print("PHASE 06: STATISTICAL & TRAIT PARAMETER EVOLUTION PIPELINE")
    print("=" * 80)
    print(f"Running {args.generations} generations with population size {args.pop_size}...")

    visualizer = EvolutionVisualizer(width=1000, height=700, num_food=50, num_predators=2)

    # 1. Primary Seed Run (Seed 42)
    print("\n[1/2] Simulating Primary Seed (Seed 42)...")
    primary_tracker = run_evolution_with_tracking(
        generations=args.generations,
        pop_size=args.pop_size,
        seed=42,
        run_label="Primary Seed (42)",
        visualizer=visualizer,
    )

    # 2. Multi-Seed Comparison Runs
    print("[2/2] Simulating Additional Seeds for Variance Analysis (Seeds 100, 777)...")
    seed_trackers = [primary_tracker]
    for s_idx, s in enumerate([100, 777], 2):
        print(f" -> Simulating Seed {s}...")
        tr = run_evolution_with_tracking(
            generations=args.generations,
            pop_size=args.pop_size,
            seed=s,
            run_label=f"Replicate-{s_idx}",
            visualizer=visualizer,
        )
        seed_trackers.append(tr)

    visualizer.close()

    # 3. Export Plots
    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    os.makedirs(plots_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("GENERATING PUBLICATION CHARTS TO `plots/`...")
    print("=" * 80)

    p1 = os.path.join(plots_dir, "phase_06_fitness_convergence.png")
    p2 = os.path.join(plots_dir, "phase_06_trait_evolution.png")
    p3 = os.path.join(plots_dir, "phase_06_genetic_diversity.png")
    p4 = os.path.join(plots_dir, "phase_06_multiseed_reproducibility.png")

    plot_fitness_convergence(primary_tracker, p1)
    plot_trait_evolution(primary_tracker, p2)
    plot_genetic_diversity(primary_tracker, p3)
    plot_multiseed_comparison(seed_trackers, p4)

    # 4. Display Trait Evolution Summary Table
    print("\n" + "=" * 80)
    print("📊 6D TRAIT PARAMETER EVOLUTION (Gen 0 vs. Final Gen)")
    print("=" * 80)
    means, stds, champs = primary_tracker.get_gene_matrix()

    header = f"{'Trait / Gene':<35} | {'Gen 0 Mean (μ)':<16} | {'Final Gen Mean (μ)':<20} | {'Selection Drift'}"
    print(header)
    print("-" * len(header))

    for idx, label in enumerate(primary_tracker.GENE_LABELS):
        g0_val = means[0, idx]
        g_final_val = means[-1, idx]
        diff = g_final_val - g0_val
        trend = f"▲ +{diff:.2f}" if diff > 0.05 else (f"▼ {diff:.2f}" if diff < -0.05 else f"▶ {diff:+.2f}")
        print(f"{label:<35} | {g0_val:<16.3f} | {g_final_val:<20.3f} | {trend}")

    print("\n" + "=" * 80)
    print("💡 KEY TAKEAWAY & ML PRINCIPLE:")
    print("  - Notice how natural selection systematically pushes 'Food Attraction' and 'Vision'")
    print("    upwards, while calibrating 'Speed' vs 'Efficiency' to avoid metabolic burnout.")
    print("  - In Phase 07, we replace these 6 fixed parameters with a NEURAL NETWORK!")
    print("=" * 80)


if __name__ == "__main__":
    main()
