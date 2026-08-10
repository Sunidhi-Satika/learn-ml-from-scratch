"""
Phase 05: Genetic Operators for Evolution

Implements Selection, Crossover (Recombination), and Mutation operators
for continuous parameter vector genomes in [0, 1]^d.
"""

import sys
import os
import random
import numpy as np
from typing import List, Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_02_genomes")))
from genome import Genome


def tournament_selection(candidates: list, k: int = 3):
    """
    Selects one winner via Tournament Selection.
    Samples k individuals at random and returns the one with highest fitness.
    """
    selected = random.sample(candidates, min(k, len(candidates)))
    return max(selected, key=lambda ind: ind.fitness)


def single_point_crossover(parent_a: Genome, parent_b: Genome) -> Tuple[Genome, Genome]:
    """
    Performs single-point crossover between two parent genomes.
    Splits gene arrays at a random index and swaps tails.
    """
    genes_a = parent_a.to_vector()
    genes_b = parent_b.to_vector()
    n_genes = len(genes_a)

    point = random.randint(1, n_genes - 1)
    child1_genes = np.concatenate([genes_a[:point], genes_b[point:]])
    child2_genes = np.concatenate([genes_b[:point], genes_a[point:]])

    return Genome(child1_genes), Genome(child2_genes)


def uniform_crossover(parent_a: Genome, parent_b: Genome, p: float = 0.5) -> Genome:
    """
    Performs uniform crossover: each gene is randomly inherited from parent A or B.
    """
    genes_a = parent_a.to_vector()
    genes_b = parent_b.to_vector()
    mask = np.random.uniform(0.0, 1.0, size=genes_a.shape) < p
    child_genes = np.where(mask, genes_a, genes_b)
    return Genome(child_genes)


def blend_crossover(parent_a: Genome, parent_b: Genome, alpha: float = 0.2) -> Genome:
    """
    Performs BLX-alpha (Blend Crossover) for continuous parameter optimization.
    Samples uniformly within extended interval: [min - alpha*d, max + alpha*d].
    """
    genes_a = parent_a.to_vector()
    genes_b = parent_b.to_vector()
    
    min_genes = np.minimum(genes_a, genes_b)
    max_genes = np.maximum(genes_a, genes_b)
    d = max_genes - min_genes
    
    low = np.maximum(0.0, min_genes - alpha * d)
    high = np.minimum(1.0, max_genes + alpha * d)
    child_genes = np.random.uniform(low, high)
    return Genome(child_genes)


def gaussian_mutation(
    genome: Genome, mutation_rate: float = 0.15, mutation_strength: float = 0.12
) -> Tuple[Genome, int]:
    """
    Applies Gaussian perturbation mutation to genes.
    Each gene has probability `mutation_rate` of being perturbed by N(0, sigma^2).
    Returns (mutated_genome, number_of_mutations_applied).
    """
    genes = genome.to_vector()
    mutations_count = 0
    
    for i in range(len(genes)):
        if np.random.uniform(0.0, 1.0) < mutation_rate:
            delta = np.random.normal(0.0, mutation_strength)
            genes[i] = np.clip(genes[i] + delta, 0.0, 1.0)
            mutations_count += 1

    return Genome(genes), mutations_count
