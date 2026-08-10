# Phase 04: Survival of the Fittest & Natural Selection

> *«Keep the best agents; eliminate the rest. The surviving champions become the parents of the next generation. Our first machine learning optimization loop has arrived: Natural Selection.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

In machine learning, **Selection Pressure** is the mechanism that filters bad parameter candidates and amplifies good parameter candidates.

### Truncation Selection & Elitism:
1. **Evaluation**: Place a population of $N$ candidates into the environment and score them.
2. **Ranking**: Sort the candidates by their fitness scores from highest to lowest.
3. **Truncation Selection (Top 25%)**: Keep only the top $K = 0.25 \times N$ candidates (the Elites).
4. **Reproduction (Cloning)**: Fill the remaining slots of the next generation by cloning the surviving elites.

### The "Clone Army" Problem (Why Pure Selection Hits a Plateau):
Without mutations or breeding:
* Generation 1 improves rapidly because the dumbest agents are eliminated immediately.
* But by Generation 4, **every individual becomes an identical clone of the single best Gen 0 founder!**
* If no agent in Gen 0 was born with high vision, the population can *never* invent it.

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a minimal, standalone template implementing a pure Truncation Selection evolutionary loop:

```python
import numpy as np

def sphere_objective(x: np.ndarray) -> float:
    """Target: minimize distance to [0.5, 0.5, 0.5] (maximize fitness)."""
    target = np.array([0.5, 0.5, 0.5])
    return float(1.0 / (1.0 + np.linalg.norm(x - target)))

# 1. Initialize random population of 20 candidates (3 parameters each)
pop = np.random.uniform(0.0, 1.0, size=(20, 3))
top_k = 5  # Top 25% elites survive

for gen in range(5):
    # 2. Evaluate Fitness
    fitnesses = np.array([sphere_objective(ind) for ind in pop])
    
    # 3. Rank & Select Elites
    sorted_indices = np.argsort(fitnesses)[::-1]
    elites = pop[sorted_indices[:top_k]]
    
    print(f"Gen {gen}: Best Fitness = {fitnesses[sorted_indices[0]]:.4f} | Avg = {np.mean(fitnesses):.4f}")
    
    # 4. Next Generation (Clone Elites)
    next_pop = []
    while len(next_pop) < len(pop):
        parent = elites[np.random.choice(top_k)]
        next_pop.append(parent.copy())
    pop = np.array(next_pop)
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`population.py`](./population.py) | `Population`, `Individual` | Manages 24 creatures, calculates composite fitness, assigns trait-based family names (e.g. `G0-SpeedScout#04`), and selects top 25% elites. |
| [`visualizer.py`](./visualizer.py) | `EvolutionVisualizer` | Multi-agent Pygame visualizer with real-time generation banners and alive counters. |
| [`run_evolution.py`](./run_evolution.py) | `main()` | Runs multi-generation natural selection and logs the takeover of champion family lineages. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_04_evolution

# 1. Interactive Visual Simulation:
python run_evolution.py --generations 5 --pop-size 24

# 2. Fast Headless Mode (Terminal Leaderboard):
python run_evolution.py --generations 8 --pop-size 24 --headless
```

### Expected Output Progression:
```
--- [GENERATION 00] ---
  Best Fitness:  448.8 | Avg: 109.9 | Elites: 6 | Extinct: 18
  Top Elite: G0-Sprinter#11 (Fitness: 448.8, Food: 8)

--- [GENERATION 01] ---
  Best Fitness:  448.8 | Avg: 364.1 | Elites: 6 | Extinct: 18
  Top Elite: G1-Sprinter#01 [G0-Sprinter#11] (Fitness: 448.8, Food: 8)

--- [GENERATION 04] ---
  Best Fitness:  448.8 | Avg: 448.8 | Population fully converged to clones of G0-Sprinter#11!
```

### 💡 Core Takeaway:
* Average population fitness rises from $109.9 \to 448.8$.
* The population converges to an identical clone army, proving that **Natural Selection alone cannot innovate without Mutation and Crossover (Phase 05)**!

## 💡 Why This Isn't Enough (Bridge to Phase 05)

Selection alone works quickly, but it ultimately creates a stagnant clone army. Clones can't invent new traits, which means the population is hard-capped by the luck of the very first generation. We need a way to create baby goats that are *different* from their parents, capable of discovering brand-new strategies. Phase 05 introduces Crossover and Mutation.
