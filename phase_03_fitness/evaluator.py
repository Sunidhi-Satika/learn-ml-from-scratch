"""
Phase 03: Standardized Agent Evaluator

Executes controlled evaluation trials over fixed time horizons to extract
accurate behavioral metrics for fitness computation.
"""

import math
import sys
import os
import numpy as np

# Add parent and phase_02 paths for module imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))

from genome import Genome
from creature import Creature
from predator import Predator
from fitness_functions import (
    FitnessFoodOnly,
    FitnessSurvivalOnly,
    FitnessSpeedOnly,
    FitnessComposite,
)


class Evaluator:
    """
    Runs fixed-step standardized trials to extract empirical performance metrics.
    """

    def __init__(self, width: int = 950, height: int = 650, num_food: int = 40, num_predators: int = 2):
        self.width = width
        self.height = height
        self.num_food = num_food
        self.num_predators = num_predators
        self.fitness_functions = [
            FitnessFoodOnly(),
            FitnessSurvivalOnly(),
            FitnessSpeedOnly(),
            FitnessComposite(),
        ]

    def evaluate_creature(
        self,
        genome: Genome,
        name: str = "TestCreature",
        max_steps: int = 600,
        num_trials: int = 3,
        base_seed: int = 100,
    ) -> dict:
        """
        Evaluates a single genome across multiple trial seeds and returns averaged metrics & fitness.
        """
        trial_metrics_list = []

        for trial_idx in range(num_trials):
            seed = base_seed + trial_idx * 17
            metrics = self._run_single_trial(genome, name, max_steps, seed)
            trial_metrics_list.append(metrics)

        # Compute mean metrics across trials
        avg_metrics = {
            "name": name,
            "genome": genome,
            "food_eaten": np.mean([m["food_eaten"] for m in trial_metrics_list]),
            "lifespan": np.mean([m["lifespan"] for m in trial_metrics_list]),
            "distance_traveled": np.mean([m["distance_traveled"] for m in trial_metrics_list]),
            "avg_speed": np.mean([m["avg_speed"] for m in trial_metrics_list]),
            "died_by_predator": any(m["died_by_predator"] for m in trial_metrics_list),
            "final_energy": np.mean([m["final_energy"] for m in trial_metrics_list]),
        }

        # Calculate scores across each fitness function
        scores = {}
        for f in self.fitness_functions:
            scores[f.name] = f.calculate(avg_metrics)

        avg_metrics["fitness_scores"] = scores
        return avg_metrics

    def _run_single_trial(self, genome: Genome, name: str, max_steps: int, seed: int) -> dict:
        np.random.seed(seed)

        start_pos = np.array([self.width / 2.0, self.height / 2.0])
        creature = Creature(position=start_pos, genome=genome, name=name)

        food_positions = np.random.uniform([35, 35], [self.width - 35, self.height - 35], size=(self.num_food, 2))
        predators = [
            Predator(
                position=np.random.uniform([50, 50], [self.width - 50, self.height - 50]),
                speed=2.5,
                vision_radius=220.0,
            )
            for _ in range(self.num_predators)
        ]

        eating_radius = 12.0
        kill_radius = 16.0
        total_distance = 0.0
        last_pos = creature.position.copy()
        died_by_pred = False

        for step in range(max_steps):
            if not creature.is_alive:
                break

            predator_positions = np.array([p.position for p in predators])

            # 1. Sense
            creature.sense(food_positions, predator_positions)

            # 2. Act
            creature.act(self.width, self.height)
            step_dist = np.linalg.norm(creature.position - last_pos)
            total_distance += step_dist
            last_pos = creature.position.copy()

            # 3. Predators Hunt
            alive_pos = np.array([creature.position]) if creature.is_alive else np.empty((0, 2))
            for p in predators:
                p.hunt(alive_pos, self.width, self.height)
                if creature.is_alive and np.linalg.norm(p.position - creature.position) <= kill_radius:
                    creature.kill()
                    died_by_pred = True
                    break

            # 4. Food Eating
            if creature.is_alive:
                dists = np.linalg.norm(food_positions - creature.position, axis=1)
                eaten = np.where(dists <= eating_radius)[0]
                for f_idx in eaten:
                    creature.eat(food_energy_gain=40.0)
                    food_positions[f_idx] = np.random.uniform(
                        [35, 35], [self.width - 35, self.height - 35]
                    )

        lifespan = creature.age
        avg_speed = total_distance / max(1, lifespan)

        return {
            "food_eaten": creature.food_eaten,
            "lifespan": lifespan,
            "distance_traveled": total_distance,
            "avg_speed": avg_speed,
            "died_by_predator": died_by_pred,
            "final_energy": creature.energy,
        }
