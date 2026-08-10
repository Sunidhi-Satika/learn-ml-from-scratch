# Phase 08: Neuroevolution (Evolving Neural Network Weights)

> *«We never wrote a single line saying 'if you see grass, steer towards it'. Instead, we placed goats with randomly scrambled 90-knob brains into the field, and Natural Selection discovered coordinated intelligence on its own!»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

**Neuroevolution** optimizes the weights of an artificial neural network using **Genetic Algorithms** instead of backpropagation or calculus:

$$\mathbf{g} = [w_1, w_2, \dots, w_{90}] \in \mathbb{R}^{90}$$

1. **Generation 0**: Goats start with random chaotic weights (most spin in circles or hit walls).
2. **Evaluation**: Goats run in the field; those that gather grass and dodge tigers score higher.
3. **Elitism ($N_{\text{elite}}=3$)**: The top champion brains are preserved directly into the next generation.
4. **Crossover & Adaptive Mutation**: Mother and father weights are blended and perturbed by Gaussian noise ($\pm \sigma$). We anneal $\sigma = 0.35 \to 0.08$ across generations to transition from broad exploration to fine-tuning.
5. **Generation 40+**: Smart, coordinated foraging and tiger evasion emerge naturally!

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a clean, minimal Neuroevolution training loop in pure NumPy that optimizes a neural network on any black-box environment:

```python
import numpy as np

class GenericNeuroevolution:
    """Universal Neuroevolution Optimizer for Neural Networks."""
    
    def __init__(self, pop_size=32, num_params=90, elitism=3):
        self.pop_size = pop_size
        self.elitism = elitism
        # Initialize population of parameter vectors
        self.pop = [np.random.randn(num_params) * 0.5 for _ in range(pop_size)]
        
    def step_generation(self, evaluate_fn, mut_rate=0.20, mut_sigma=0.15):
        # 1. Evaluate all candidates
        fitnesses = np.array([evaluate_fn(weights) for weights in self.pop])
        sorted_indices = np.argsort(fitnesses)[::-1]
        
        # 2. Elitism: preserve top champions
        next_pop = [self.pop[idx].copy() for idx in sorted_indices[:self.elitism]]
        
        # 3. Tournament selection & mutation for offspring
        while len(next_pop) < self.pop_size:
            candidates = np.random.choice(self.pop_size, size=3, replace=False)
            parent = self.pop[candidates[np.argmax(fitnesses[candidates])]].copy()
            
            # Gaussian mutation
            for i in range(len(parent)):
                if np.random.rand() < mut_rate:
                    parent[i] += np.random.normal(0.0, mut_sigma)
            next_pop.append(parent)
            
        self.pop = next_pop
        return float(np.max(fitnesses)), float(np.mean(fitnesses))

# Mock environment fitness function:
def mock_env_fitness(weights):
    # Target: maximize weights alignment to a secret policy vector
    secret_target = np.ones(90) * 0.5
    return float(100.0 / (1.0 + np.linalg.norm(weights - secret_target)))

# Train for 20 generations:
ne = GenericNeuroevolution(pop_size=32, num_params=90)
for gen in range(20):
    best_f, mean_f = ne.step_generation(mock_env_fitness)
    if gen % 5 == 0:
        print(f"Gen {gen:02d}: Best Fitness = {best_f:.2f} | Mean Fitness = {mean_f:.2f}")
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`neuro_population.py`](./neuro_population.py) | `NeuroPopulation`, `NeuroIndividual` | Manages 32 neural goats with 90-weight brains, implements adaptive mutation decay ($\sigma = 0.35 \to 0.08$), blend crossover, and checkpoint saving. |
| [`neuro_world_sim.py`](./neuro_world_sim.py) | `NeuroWorldSim` | Pygame multi-agent world with **Click-to-Inspect Live Brain HUD**—click any goat to see its 90 synapses firing live in the sidebar! |
| [`run_neuroevolution.py`](./run_neuroevolution.py) | `main()` | Automated training pipeline with multi-trial clean evaluation, exporting 3 publication charts to `plots/`. |
| [`WHY_IS_ML_SO_RANDOM.md`](./WHY_IS_ML_SO_RANDOM.md) | Document | Deep dive explaining Local Optima, The 3 Dice Rolls, and why we transition to Calculus. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_08_neuroevolution

# 1. Fast Headless Deep Training (40 Generations):
python run_neuroevolution.py --generations 40 --pop-size 32 --headless

# 2. Interactive Visual Arena (Click any goat to see its brain fire!):
python run_neuroevolution.py --generations 12 --pop-size 24
```

### Expected 40-Generation Learning Progression:
```
Gen  | Best Fitness   | Avg Fitness    | Total Grass  | Tiger Deaths
--------------------------------------------------------------------------------
0    | 222.1          | 21.4           | 12           | 31
10   | 324.1          | 92.8           | 40           | 25
20   | 322.3          | 135.2          | 51           | 13
30   | 275.8          | 123.3          | 51           | 19
36   | 424.7          | 178.5          | 87           | 19
39   | 422.0          | 186.4 🥇       | 92           | 17
```

### 📈 Exported Artifacts:
* 💾 Champion Weights: [`checkpoints/best_neuro_brain.npy`](../checkpoints/best_neuro_brain.npy)
* 📊 Learning Curve: [`plots/phase_08_neuroevolution_learning_curve.png`](../plots/phase_08_neuroevolution_learning_curve.png)
* 🌿 Grass vs. Deaths: [`plots/phase_08_grass_and_survival.png`](../plots/phase_08_grass_and_survival.png)
* 🧬 Synapse Matrix: [`plots/phase_08_champion_synapse_matrix.png`](../plots/phase_08_champion_synapse_matrix.png)

---

## 💡 Why This Isn't Enough (Bridge to Phase 09)

The evolved brain completely crushed the training arena, but we only ever tested it in ONE environment—the exact same field where it trained. Does the goat actually understand the spatial rules of survival, or did it merely memorise the specific grass positions and tiger spawns? To prove true intelligence, we must drop it somewhere it has never been before. That's exactly what we test in Phase 09.
