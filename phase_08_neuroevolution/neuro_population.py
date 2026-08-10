"""
Phase 08: Enhanced Neuroevolution Population Manager

Optimized for 90-parameter weight spaces:
1. Adaptive mutation decay (explores broadly in early gens, fine-tunes in late gens).
2. Clean multi-seed evaluation stability.
3. Synaptic blend & uniform crossovers.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))

from neural_net import NeuralNet
from fitness_functions import FitnessComposite


class NeuroIndividual:
    def __init__(
        self,
        brain: NeuralNet,
        generation: int,
        individual_id: int,
        parent_a_name: str = "",
        parent_b_name: str = "",
        mutations: int = 0,
    ):
        self.brain = brain
        self.generation = generation
        self.individual_id = individual_id
        self.parent_a_name = parent_a_name
        self.parent_b_name = parent_b_name
        self.mutations = mutations

        self.name = f"G{generation}-NeuralGoat#{individual_id:02d}"

        if parent_a_name and parent_b_name:
            mut_tag = f"+m{mutations}" if mutations > 0 else "pure"
            self.display_name = f"{self.name} [{parent_a_name.split(' ')[0]} x {parent_b_name.split(' ')[0]} ({mut_tag})]"
        elif parent_a_name:
            mut_tag = f"+m{mutations}" if mutations > 0 else "clone"
            self.display_name = f"{self.name} [Elite of {parent_a_name.split(' ')[0]} ({mut_tag})]"
        else:
            self.display_name = self.name

        self.fitness = 0.0
        self.food_eaten = 0
        self.lifespan = 0
        self.died_by_predator = False


class NeuroPopulation:
    def __init__(
        self,
        size: int = 36,
        elitism_count: int = 3,
        crossover_prob: float = 0.85,
        initial_mutation_rate: float = 0.20,
        initial_mutation_strength: float = 0.35,
        min_mutation_strength: float = 0.08,
        tournament_k: int = 3,
    ):
        self.size = size
        self.elitism_count = min(elitism_count, size)
        self.crossover_prob = crossover_prob
        self.mutation_rate = initial_mutation_rate
        self.mutation_strength = initial_mutation_strength
        self.min_mutation_strength = min_mutation_strength
        self.tournament_k = tournament_k

        self.generation = 0
        self.individuals: List[NeuroIndividual] = []
        self.history: List[Dict] = []
        self.fitness_calculator = FitnessComposite()

        self._init_generation_zero()

    def _init_generation_zero(self):
        self.individuals = []
        for i in range(1, self.size + 1):
            brain = NeuralNet(input_dim=8, hidden_dim=8, output_dim=2)
            ind = NeuroIndividual(brain=brain, generation=0, individual_id=i)
            self.individuals.append(ind)

    def rank_and_select(self) -> Tuple[List[NeuroIndividual], Dict]:
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=True)

        elites = self.individuals[: self.elitism_count]
        fitnesses = [ind.fitness for ind in self.individuals]
        food_counts = [ind.food_eaten for ind in self.individuals]
        pred_deaths = sum(1 for ind in self.individuals if ind.died_by_predator)

        stats = {
            "generation": self.generation,
            "best_fitness": float(np.max(fitnesses)),
            "avg_fitness": float(np.mean(fitnesses)),
            "worst_fitness": float(np.min(fitnesses)),
            "std_fitness": float(np.std(fitnesses)),
            "total_food_eaten": int(np.sum(food_counts)),
            "max_food_eaten": int(np.max(food_counts)),
            "predator_deaths": pred_deaths,
            "best_individual": self.individuals[0].display_name,
            "best_weights": self.individuals[0].brain.get_weights_flat(),
            "elites": [e.display_name for e in elites],
            "current_mut_strength": self.mutation_strength,
        }
        self.history.append(stats)
        return elites, stats

    def evolve_next_generation(self, max_gens: int = 50):
        self.generation += 1
        new_individuals: List[NeuroIndividual] = []
        counter = 1

        # Adaptive mutation annealing: gradually cool down mutation step size
        decay_factor = max(0.0, 1.0 - (self.generation / max_gens))
        self.mutation_strength = max(
            self.min_mutation_strength,
            0.35 * decay_factor + self.min_mutation_strength * (1.0 - decay_factor),
        )

        # 1. Elitism: preserve top champions unchanged
        for elite in self.individuals[: self.elitism_count]:
            clone_brain = NeuralNet(8, 8, 2)
            clone_brain.set_weights_flat(elite.brain.get_weights_flat())
            preserved = NeuroIndividual(
                brain=clone_brain,
                generation=self.generation,
                individual_id=counter,
                parent_a_name=elite.name,
                parent_b_name="",
                mutations=0,
            )
            new_individuals.append(preserved)
            counter += 1

        # 2. Reproduction for remaining slots
        while len(new_individuals) < self.size:
            parent_a = self._tournament_select()
            parent_b = self._tournament_select()

            if np.random.uniform(0.0, 1.0) < self.crossover_prob:
                child_weights = self._blend_weight_crossover(
                    parent_a.brain.get_weights_flat(),
                    parent_b.brain.get_weights_flat(),
                )
            else:
                child_weights = parent_a.brain.get_weights_flat().copy()

            child_weights, mut_count = self._gaussian_weight_mutate(child_weights)

            child_brain = NeuralNet(8, 8, 2)
            child_brain.set_weights_flat(child_weights)

            child = NeuroIndividual(
                brain=child_brain,
                generation=self.generation,
                individual_id=counter,
                parent_a_name=parent_a.name,
                parent_b_name=parent_b.name,
                mutations=mut_count,
            )
            new_individuals.append(child)
            counter += 1

        self.individuals = new_individuals

    def _tournament_select(self) -> NeuroIndividual:
        candidates = np.random.choice(self.individuals, size=min(self.tournament_k, len(self.individuals)), replace=False)
        return max(candidates, key=lambda ind: ind.fitness)

    def _blend_weight_crossover(self, weights_a: np.ndarray, weights_b: np.ndarray) -> np.ndarray:
        # 50% chance uniform, 50% chance arithmetic blend
        if np.random.uniform(0.0, 1.0) < 0.5:
            mask = np.random.uniform(0.0, 1.0, size=weights_a.shape) < 0.5
            return np.where(mask, weights_a, weights_b)
        else:
            alpha = np.random.uniform(-0.1, 1.1, size=weights_a.shape)
            return weights_a + alpha * (weights_b - weights_a)

    def _gaussian_weight_mutate(self, weights: np.ndarray) -> Tuple[np.ndarray, int]:
        w = weights.copy()
        mut_count = 0
        for i in range(len(w)):
            if np.random.uniform(0.0, 1.0) < self.mutation_rate:
                w[i] += np.random.normal(0.0, self.mutation_strength)
                mut_count += 1
        return w, mut_count

    def save_champion_checkpoint(self, filepath: str):
        if len(self.history) > 0:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            np.save(filepath, self.history[-1]["best_weights"])
            print(f" -> Checkpoint saved: {filepath}")
