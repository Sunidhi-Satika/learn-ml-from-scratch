"""
Phase 06: Metrics & Trait Parameter Tracker

Collects per-generation statistical distributions for fitness, individual gene trajectories,
and genetic diversity across populations.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_05_crossover_mutation")))

from genome import Genome
from ga_population import GAPopulation, GAIndividual


class MetricsTracker:
    """
    Records fine-grained population and gene statistics across generations.
    """

    GENE_LABELS = [
        "Speed (g_speed)",
        "Turning Agility (g_turn)",
        "Vision Radius (g_vision)",
        "Food Attraction (g_attraction)",
        "Predator Fear (g_fear)",
        "Metabolic Efficiency (g_efficiency)",
    ]

    def __init__(self, run_label: str = "Run-1", seed: int = 42):
        self.run_label = run_label
        self.seed = seed
        self.generations: List[int] = []
        
        # Fitness tracking
        self.best_fitness: List[float] = []
        self.mean_fitness: List[float] = []
        self.std_fitness: List[float] = []
        self.median_fitness: List[float] = []
        self.min_fitness: List[float] = []

        # Gene parameter trajectories: shape (num_genes, num_generations)
        self.gene_means: List[np.ndarray] = []  # each element is shape (6,)
        self.gene_stds: List[np.ndarray] = []   # each element is shape (6,)
        self.champ_genes: List[np.ndarray] = [] # each element is shape (6,)

        # Champion metadata
        self.champions: List[str] = []
        self.trait_counts: List[Dict[str, int]] = []

    def record_generation(self, pop: GAPopulation):
        gen = pop.generation
        self.generations.append(gen)

        fitnesses = np.array([ind.fitness for ind in pop.individuals], dtype=np.float64)
        all_genes = np.array([ind.genome.to_vector() for ind in pop.individuals], dtype=np.float64)  # (N, 6)

        # 1. Fitness Stats
        best_f = float(np.max(fitnesses))
        mean_f = float(np.mean(fitnesses))
        std_f = float(np.std(fitnesses))
        med_f = float(np.median(fitnesses))
        min_f = float(np.min(fitnesses))

        self.best_fitness.append(best_f)
        self.mean_fitness.append(mean_f)
        self.std_fitness.append(std_f)
        self.median_fitness.append(med_f)
        self.min_fitness.append(min_f)

        # 2. Gene Parameter Trajectories
        g_mean = np.mean(all_genes, axis=0)  # (6,)
        g_std = np.std(all_genes, axis=0)    # (6,)

        best_idx = int(np.argmax(fitnesses))
        champ_g = all_genes[best_idx].copy()

        self.gene_means.append(g_mean)
        self.gene_stds.append(g_std)
        self.champ_genes.append(champ_g)
        self.champions.append(pop.individuals[best_idx].display_name)

        # 3. Trait distribution
        counts = {}
        for ind in pop.individuals:
            counts[ind.trait] = counts.get(ind.trait, 0) + 1
        self.trait_counts.append(counts)

    def get_gene_matrix(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
            means: shape (G, 6)
            stds: shape (G, 6)
            champs: shape (G, 6)
        """
        return (
            np.array(self.gene_means),
            np.array(self.gene_stds),
            np.array(self.champ_genes),
        )
