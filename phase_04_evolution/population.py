"""
Phase 04: Population & Natural Selection Engine

Manages a population of genomes across generations, implements natural selection
based on fitness rankings, and tracks lineages.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))

from genome import Genome
from fitness_functions import FitnessComposite


def classify_trait(genome: Genome) -> str:
    """Classifies a genome into a human-readable phenotypic trait."""
    g = genome.genes
    # [speed, turn, vision, attraction, fear, efficiency]
    speed, turn, vision, attraction, fear, efficiency = g[0], g[1], g[2], g[3], g[4], g[5]

    if vision >= 0.55 and attraction >= 0.55:
        return "SpeedScout" if speed >= 0.55 else "Scout"
    elif speed >= 0.70:
        return "Sprinter"
    elif speed <= 0.30 and efficiency >= 0.55:
        return "Glider"
    elif fear >= 0.70:
        return "Sentinel"
    elif attraction >= 0.60:
        return "Forager"
    elif turn >= 0.75:
        return "Spinner"
    else:
        return "Wanderer"


class Individual:
    """Represents an agent with its genome, lineage, and performance records."""

    def __init__(self, genome: Genome, generation: int, lineage_id: str, individual_id: int):
        self.genome = genome
        self.generation = generation
        self.lineage_id = lineage_id
        self.individual_id = individual_id
        self.trait = classify_trait(genome)
        self.name = f"G{generation}-{self.trait}#{individual_id:02d}"
        if lineage_id and lineage_id != self.name:
            self.display_name = f"{self.name} [{lineage_id}]"
        else:
            self.display_name = self.name

        self.fitness = 0.0
        self.food_eaten = 0
        self.lifespan = 0
        self.died_by_predator = False


class Population:
    """
    Manages generation progression, fitness ranking, and elite selection.
    """

    def __init__(self, size: int = 24, survival_rate: float = 0.25):
        self.size = size
        self.survival_rate = survival_rate
        self.num_elites = max(1, int(size * survival_rate))
        self.generation = 0
        self.individuals: List[Individual] = []
        self.history: List[Dict] = []
        self.fitness_calculator = FitnessComposite()

        self._init_generation_zero()

    def _init_generation_zero(self):
        """Initializes Generation 0 with diverse random genomes."""
        self.individuals = []
        for i in range(1, self.size + 1):
            g = Genome()
            ind = Individual(genome=g, generation=0, lineage_id="", individual_id=i)
            ind.lineage_id = ind.name
            ind.display_name = ind.name
            self.individuals.append(ind)

    def rank_and_select(self) -> Tuple[List[Individual], Dict]:
        """
        Ranks the current generation by fitness and extracts top performing elites.
        """
        # Sort descending by fitness
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=True)

        elites = self.individuals[: self.num_elites]
        fitnesses = [ind.fitness for ind in self.individuals]

        stats = {
            "generation": self.generation,
            "best_fitness": float(np.max(fitnesses)),
            "avg_fitness": float(np.mean(fitnesses)),
            "worst_fitness": float(np.min(fitnesses)),
            "best_individual": elites[0].display_name,
            "best_genome": elites[0].genome,
            "top_lineages": [e.lineage_id for e in elites],
        }
        self.history.append(stats)
        return elites, stats

    def create_next_generation(self, elites: List[Individual]):
        """
        Creates the next generation by reproducing the surviving elites (asexual cloning in Phase 04).
        """
        self.generation += 1
        new_individuals = []
        clones_per_elite = self.size // len(elites)
        remainder = self.size % len(elites)

        counter = 1
        for e_idx, parent in enumerate(elites):
            copies = clones_per_elite + (1 if e_idx < remainder else 0)
            for _ in range(copies):
                # Pure selection: exact copy of parent's genome
                child_genome = Genome(parent.genome.to_vector())
                child = Individual(
                    genome=child_genome,
                    generation=self.generation,
                    lineage_id=parent.lineage_id,
                    individual_id=counter,
                )
                new_individuals.append(child)
                counter += 1

        self.individuals = new_individuals
