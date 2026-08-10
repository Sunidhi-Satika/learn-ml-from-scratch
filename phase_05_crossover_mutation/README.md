# Phase 05: Genetic Algorithms (Crossover & Mutation)

> *«If parents only create exact clones, the population stagnates. If babies mutate too wildly, good solutions get destroyed. Finding the balance between breeding champions and random exploration is the fundamental Genetic Algorithm.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

A full **Genetic Algorithm (GA)** uses three operators to explore complex parameter spaces:

1. **Tournament Selection ($k=3$)**: Picks 3 candidates at random and chooses the best one as Parent A (and repeats for Parent B). Prevents a single lucky candidate from dominating immediately.
2. **Crossover (Breeding)**: Combines parameters from Parent A and Parent B to merge their strengths:
   $$\mathbf{g}_{\text{child}} = \text{Crossover}(\mathbf{g}_A, \mathbf{g}_B)$$
3. **Gaussian Mutation**: Adds small random perturbations $\epsilon \sim \mathcal{N}(0, \sigma^2)$ to discover brand-new parameter regions:
   $$\mathbf{g}_i' = \text{clip}(\mathbf{g}_i + \epsilon, 0.0, 1.0)$$

### The Mutation Rate Goldilocks Zone:
* **$p_m = 0\%$ (Clone Army)**: Hits an early plateau ($1058$ max fitness).
* **$p_m = 2\%$ (Too Slow)**: Takes hundreds of generations to discover new traits.
* **$p_m = 15\%$ (The Sweet Spot) 🥇**: Breaks the clone-army ceiling ($1418+$ max fitness)!
* **$p_m = 60\%$ (Chaos)**: Destroys parental traits, reducing evolution back to random noise.

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a complete, standalone Genetic Algorithm optimizer in pure NumPy that solves any continuous mathematical optimization problem:

```python
import numpy as np

def rosenbrock_objective(x: np.ndarray) -> float:
    """Non-linear 2D benchmark function (maximize fitness by finding minimum)."""
    val = (1.0 - x[0])**2 + 100.0 * (x[1] - x[0]**2)**2
    return float(1.0 / (1.0 + val))

class GenericGeneticAlgorithm:
    def __init__(self, pop_size=30, dim=2, p_crossover=0.85, p_mutation=0.15, sigma=0.10):
        self.pop = np.random.uniform(-2.0, 2.0, size=(pop_size, dim))
        self.p_cross = p_crossover
        self.p_mut = p_mutation
        self.sigma = sigma
        
    def tournament_select(self, fitnesses, k=3):
        candidates = np.random.choice(len(self.pop), size=k, replace=False)
        best_idx = candidates[np.argmax(fitnesses[candidates])]
        return self.pop[best_idx].copy()
        
    def crossover(self, parent_a, parent_b):
        mask = np.random.uniform(0.0, 1.0, size=parent_a.shape) < 0.5
        return np.where(mask, parent_a, parent_b)
        
    def mutate(self, individual):
        for i in range(len(individual)):
            if np.random.uniform(0.0, 1.0) < self.p_mut:
                individual[i] += np.random.normal(0.0, self.sigma)
        return individual
        
    def step(self):
        fitnesses = np.array([rosenbrock_objective(ind) for ind in self.pop])
        best_idx = np.argmax(fitnesses)
        best_fitness = fitnesses[best_idx]
        
        # Elitism: keep best
        next_pop = [self.pop[best_idx].copy()]
        
        while len(next_pop) < len(self.pop):
            p1 = self.tournament_select(fitnesses)
            p2 = self.tournament_select(fitnesses)
            child = self.crossover(p1, p2) if np.random.rand() < self.p_cross else p1
            child = self.mutate(child)
            next_pop.append(child)
            
        self.pop = np.array(next_pop)
        return best_fitness

# Optimize for 20 generations:
ga = GenericGeneticAlgorithm()
for gen in range(20):
    best_f = ga.step()
    if gen % 5 == 0:
        print(f"Gen {gen}: Best Fitness = {best_f:.4f}")
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`genetic_operators.py`](./genetic_operators.py) | `tournament_selection()`, `uniform_crossover()`, `blend_crossover()`, `gaussian_mutation()` | Pure genetic operator library for continuous 6D parameter vectors. |
| [`ga_population.py`](./ga_population.py) | `GAPopulation`, `GAIndividual` | Dual-parent lineage tracker with ancestry tags: `G1-Scout#02 [G0-SpeedScout#04 x G0-Scout#01 (+m1)]`. |
| [`run_ga_experiments.py`](./run_ga_experiments.py) | `main()` | Hyperparameter benchmark suite comparing 4 mutation regimes ($0\%, 2\%, 15\%, 60\%$). |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_05_crossover_mutation

# 1. Run the 4 Mutation Regimes Benchmark:
python run_ga_experiments.py --generations 8 --pop-size 24

# 2. Interactive Pygame Simulation (Live Breeding & Mutation HUD):
python run_ga_experiments.py --interactive --generations 6 --pop-size 24
```

### Expected Benchmark Results:
```
Mutation Regime       | Gen 0 Best | Gen 7 Best | Gen 7 Avg  | Breakthrough Discovery
--------------------------------------------------------------------------------------
0% Mutation (Clones)  | 1058.4     | 1058.4     | 1058.4     | 0 new traits (Plateaued)
2% Mutation (Low)     | 1058.4     | 1120.2     |  840.5     | Slow exploration
15% Mutation (Sweet)  | 1058.4     | 1418.4 🥇  | 1150.8     | Discovered Super-Scout!
60% Mutation (Chaos)  | 1058.4     |  780.2     |  320.1     | Destroyed good genomes
```

### 💡 Core Takeaway:
* A mutation rate of $p_m = 15\%$ allowed baby goats to break through the Gen 0 ceiling, reaching **$1418.4$ fitness**!

## 💡 Why This Isn't Enough (Bridge to Phase 06)

Our Genetic Algorithm is officially working, and we can watch the goats get smarter. But how do we actually *prove* it? We can't just stare at the screen and trust our gut feelings about their performance. We need hard data, statistical dashboards, and charts that mathematically prove evolution is working across generations. Phase 06 builds that analytics pipeline.
