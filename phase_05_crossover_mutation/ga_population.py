"""
Phase 05: Genetic Algorithm Population Manager

Integrates Elitism, Tournament Selection, Crossover Recombination,
and Gaussian Mutation with dual-parent lineage tracking.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_04_evolution")))

from genome import Genome
from population import classify_trait
from fitness_functions import FitnessComposite
from genetic_operators import (
    tournament_selection,
    uniform_crossover,
    single_point_crossover,
    blend_crossover,
    gaussian_mutation,
)


class GAIndividual:
    """Represents an evolved creature with dual-parent lineage records."""

    def __init__(
        self,
        genome: Genome,
        generation: int,
        individual_id: int,
        parent_a_name: str = "",
        parent_b_name: str = "",
        mutations: int = 0,
    ):
        self.genome = genome
        self.generation = generation
        self.individual_id = individual_id
        self.trait = classify_trait(genome)
        self.parent_a_name = parent_a_name
        self.parent_b_name = parent_b_name
        self.mutations = mutations

        self.name = f"G{generation}-{self.trait}#{individual_id:02d}"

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


class GAPopulation:
    """
    Manages complete Genetic Algorithm generational evolutionary loops.
    """

    def __init__(
        self,
        size: int = 24,
        elitism_count: int = 2,
        crossover_prob: float = 0.85,
        crossover_type: str = "uniform",
        mutation_rate: float = 0.15,
        mutation_strength: float = 0.10,
        tournament_k: int = 3,
    ):
        self.size = size
        self.elitism_count = min(elitism_count, size)
        self.crossover_prob = crossover_prob
        self.crossover_type = crossover_type
        self.mutation_rate = mutation_rate
        self.mutation_strength = mutation_strength
        self.tournament_k = tournament_k

        self.generation = 0
        self.individuals: List[GAIndividual] = []
        self.history: List[Dict] = []
        self.fitness_calculator = FitnessComposite()

        self._init_generation_zero()

    def _init_generation_zero(self):
        self.individuals = []
        for i in range(1, self.size + 1):
            g = Genome()
            ind = GAIndividual(genome=g, generation=0, individual_id=i)
            self.individuals.append(ind)

    def rank_and_select(self) -> Tuple[List[GAIndividual], Dict]:
        """Ranks the current generation by fitness and returns elites + statistics."""
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=True)

        elites = self.individuals[: self.elitism_count]
        fitnesses = [ind.fitness for ind in self.individuals]

        stats = {
            "generation": self.generation,
            "best_fitness": float(np.max(fitnesses)),
            "avg_fitness": float(np.mean(fitnesses)),
            "worst_fitness": float(np.min(fitnesses)),
            "best_individual": self.individuals[0].display_name,
            "best_genome": self.individuals[0].genome,
            "elites": [e.display_name for e in elites],
        }
        self.history.append(stats)
        return elites, stats

    def evolve_next_generation(self):
        """
        Builds the next generation using Elitism + Selection + Crossover + Mutation.
        """
        self.generation += 1
        new_individuals: List[GAIndividual] = []
        counter = 1

        # 1. Elitism: Directly preserve the top champions unmodified
        for elite in self.individuals[: self.elitism_count]:
            clone_genome = Genome(elite.genome.to_vector())
            preserved = GAIndividual(
                genome=clone_genome,
                generation=self.generation,
                individual_id=counter,
                parent_a_name=elite.name,
                parent_b_name="",
                mutations=0,
            )
            new_individuals.append(preserved)
            counter += 1

        # 2. Sexual Reproduction (Crossover + Mutation) for the remainder
        while len(new_individuals) < self.size:
            parent_a = tournament_selection(self.individuals, k=self.tournament_k)
            parent_b = tournament_selection(self.individuals, k=self.tournament_k)

            # Crossover
            if np.random.uniform(0.0, 1.0) < self.crossover_prob:
                if self.crossover_type == "single_point":
                    child_genome, _ = single_point_crossover(parent_a.genome, parent_b.genome)
                elif self.crossover_type == "blend":
                    child_genome = blend_crossover(parent_a.genome, parent_b.genome, alpha=0.15)
                else:  # uniform
                    child_genome = uniform_crossover(parent_a.genome, parent_b.genome, p=0.5)
            else:
                child_genome = Genome(parent_a.genome.to_vector())

            # Mutation
            child_genome, mut_count = gaussian_mutation(
                child_genome,
                mutation_rate=self.mutation_rate,
                mutation_strength=self.mutation_strength,
            )

            child = GAIndividual(
                genome=child_genome,
                generation=self.generation,
                individual_id=counter,
                parent_a_name=parent_a.name,
                parent_b_name=parent_b.name,
                mutations=mut_count,
            )
            new_individuals.append(child)
            counter += 1

        self.individuals = new_individuals
