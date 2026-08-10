"""
Phase 03: Fitness Formulation & Reward Hacking Experiments

Demonstrates empirical reward hacking: how different objective functions F(state)
rank completely different agents as '#1', revealing Goodhart's Law.
"""

import os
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

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))

from genome import Genome
from creature import Creature
from predator import Predator
from evaluator import Evaluator
from fitness_functions import (
    FitnessFoodOnly,
    FitnessSurvivalOnly,
    FitnessSpeedOnly,
    FitnessComposite,
)


def run_headless_comparison():
    print("=" * 80)
    print("PHASE 03: REWARD HACKING & OBJECTIVE FUNCTION COMPARISON MATRIX")
    print("=" * 80)

    # 1. Define candidate archetypes
    candidates = [
        ("Sprinter (Speed Hack)", Genome([1.0, 0.2, 0.0, 0.5, 0.1, 0.1])),
        ("Scout (Balanced)", Genome([0.4, 0.7, 1.0, 1.0, 0.8, 0.8])),
        ("Glider (Survival Hack)", Genome([0.05, 0.3, 0.5, 0.3, 0.7, 1.0])),
        ("Glutton (Fearless)", Genome([0.6, 0.6, 0.7, 1.0, 0.0, 0.6])),
        ("Random-Alpha", Genome([0.35, 0.50, 0.40, 0.80, 0.30, 0.50])),
        ("Random-Beta", Genome([0.75, 0.90, 0.20, 0.40, 0.10, 0.20])),
    ]

    evaluator = Evaluator(width=950, height=650, num_food=45, num_predators=2)

    print("\nRunning standardized multi-seed evaluation trials (3 trials x 600 max steps per candidate)...")
    results = []
    for name, genome in candidates:
        res = evaluator.evaluate_creature(genome, name=name, max_steps=600, num_trials=3, base_seed=42)
        results.append(res)
        print(f" -> Evaluated {name:<24} | Food: {res['food_eaten']:.1f} | Lifespan: {res['lifespan']:.0f} | Speed: {res['avg_speed']:.2f}")

    print("\n" + "=" * 80)
    print("EMPIRICAL METRICS BREAKDOWN")
    print("=" * 80)
    header = f"{'Agent Name':<24} | {'Food Eaten':<10} | {'Lifespan':<10} | {'Avg Speed':<10} | {'Died Predator':<14}"
    print(header)
    print("-" * len(header))
    for r in results:
        pred_str = "YES" if r["died_by_predator"] else "NO"
        print(f"{r['name']:<24} | {r['food_eaten']:<10.1f} | {r['lifespan']:<10.0f} | {r['avg_speed']:<10.2f} | {pred_str:<14}")

    # 2. Leaderboard Matrix across the 4 Objective Functions
    print("\n" + "=" * 80)
    print("🏆 REWARD HACKING RANKING MATRIX: WHO WINS UNDER DIFFERENT OBJECTIVES?")
    print("=" * 80)

    fitness_types = [
        "Food Only",
        "Survival Only (Hacked)",
        "Speed Only (Hacked)",
        "Balanced Composite",
    ]

    for f_name in fitness_types:
        sorted_by_f = sorted(results, key=lambda r: r["fitness_scores"][f_name], reverse=True)
        print(f"\n[Objective: {f_name.upper()}]")
        for rank, r in enumerate(sorted_by_f, 1):
            score = r["fitness_scores"][f_name]
            tag = " 🥇 (WINNER)" if rank == 1 else ""
            print(f"  {rank}. {r['name']:<24} => Fitness Score: {score:7.2f}{tag}")

    print("\n" + "=" * 80)
    print("💡 KEY TAKEAWAY & ML PRINCIPLE:")
    print("  «A learning system optimizes the exact objective you give it, not your human intent.»")
    print("  - If you optimize 'Survival Only', you evolve stationary gliders that do nothing.")
    print("  - If you optimize 'Speed Only', you evolve suicidal sprinters.")
    print("  - In Phase 04, we use 'Balanced Composite' to drive actual evolutionary selection!")
    print("=" * 80)


def main():
    run_headless_comparison()


if __name__ == "__main__":
    main()
