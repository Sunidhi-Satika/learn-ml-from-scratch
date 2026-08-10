# Phase 06: Statistical Metrics & Trait Parameter Visualizations

> *«You can't optimize what you can't measure. Staring at goats running on a screen is fun, but to actually understand the machine learning process, we need to rip open the hood and graph the math.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

Imagine watching 10 generations of goats evolve on your screen, but having absolutely NO charts to look at. You might think they look slightly faster, or maybe they are just getting lucky with where the food spawned? Without hard statistical evidence, you'd have no idea if anything was actually improving!

In machine learning, we never evaluate a model by "just looking at it." We need to track exactly what the optimization process is doing to our parameters:

* **Fitness Convergence:** Is the average score of the population actually going up over time, or is it just randomly fluctuating? 
* **Trait Drift:** Are the goats actively evolving to be faster, or did the speed dial just randomly drift? Tracking the exact parameter trajectories proves that selection pressure is real.
* **Diversity Decay:** If all surviving goats look absolutely identical (variance drops to zero), natural selection has nothing left to work with—it's optimization suicide! We must track if our population is too narrow.
* **Reproducibility:** Did our algorithm work because of a lucky starting seed, or does it reliably converge to a good solution every single time we run it?

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a clean, minimal metrics logging class and Matplotlib visualization template for tracking optimization trajectories:

```python
import numpy as np
import matplotlib.pyplot as plt

class GenericMetricsTracker:
    """Tracks scalar distributions and parameter trajectories across iterations."""
    
    def __init__(self, param_names):
        self.param_names = param_names
        self.history = []
        
    def record(self, iteration: int, fitnesses: np.ndarray, params: np.ndarray):
        # params shape: (num_individuals, num_params)
        record = {
            "iter": iteration,
            "best_fit": float(np.max(fitnesses)),
            "mean_fit": float(np.mean(fitnesses)),
            "std_fit": float(np.std(fitnesses)),
            "param_means": np.mean(params, axis=0),
            "param_stds": np.std(params, axis=0),
        }
        self.history.append(record)
        
    def plot_convergence(self, filename="convergence.png"):
        iters = [h["iter"] for h in self.history]
        bests = [h["best_fit"] for h in self.history]
        means = [h["mean_fit"] for h in self.history]
        stds = [h["std_fit"] for h in self.history]
        
        plt.figure(figsize=(8, 4))
        plt.fill_between(iters, np.array(means) - np.array(stds), np.array(means) + np.array(stds), alpha=0.2, color="blue")
        plt.plot(iters, bests, "gold", label="Best Fitness")
        plt.plot(iters, means, "blue", label="Mean Fitness (μ)")
        plt.title("Convergence Curve (μ ± σ)")
        plt.xlabel("Generation")
        plt.ylabel("Fitness")
        plt.legend()
        plt.savefig(filename)
        plt.close()
        print(f"Saved: {filename}")

# Example: record 5 iterations of 20 individuals with 3 parameters
tracker = GenericMetricsTracker(["Speed", "Vision", "Fear"])
for gen in range(5):
    mock_fitness = np.random.normal(100 + gen * 20, 15, size=20)
    mock_params = np.random.uniform(0.0, 1.0, size=(20, 3))
    tracker.record(gen, mock_fitness, mock_params)
tracker.plot_convergence()
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`metrics_tracker.py`](./metrics_tracker.py) | `MetricsTracker` | Records generation-by-generation fitness distributions and computes the 6D continuous gene means ($\mu$) and standard deviations ($\sigma$). |
| [`plotter.py`](./plotter.py) | `plot_all_metrics()` | Dark-themed Matplotlib plotting engine that exports 4 publication-quality figures. |
| [`run_phase_06_analysis.py`](./run_phase_06_analysis.py) | `main()` | Orchestrates a 10-generation multi-seed simulation across Seeds 42, 100, and 777. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_06_statistics_viz
python run_phase_06_analysis.py --generations 10 --pop-size 24
```

### Empirical 6D Gene Evolution Table (Gen 0 vs Gen 10):
```
Trait / Gene Parameter              | Gen 0 Mean (μ)   | Gen 10 Mean (μ)  | Selection Drift
-----------------------------------------------------------------------------------------------
Speed (g_speed)                     | 0.391            | 0.790            | ▲ +0.40 (Faster)
Turning Agility (g_turn)            | 0.558            | 0.911            | ▲ +0.35 (Sharper)
Vision Radius (g_vision)            | 0.526            | 0.656            | ▲ +0.13 (Broader)
Food Attraction (g_attraction)      | 0.457            | 0.731            | ▲ +0.27 (Attracted)
Predator Fear (g_fear)              | 0.479            | 0.194            | ▼ -0.28 (Calibrated)
Metabolic Efficiency (g_efficiency) | 0.473            | 0.547            | ▲ +0.07 (Efficient)
```

### 📈 4 Generated Publication Charts in [`plots/`](../plots):
1. `phase_06_fitness_convergence.png`: Best vs Mean fitness with $\pm 1\sigma$ variance envelope.
2. `phase_06_trait_evolution.png`: 6-panel subplot tracking the exact evolutionary drift of every trait.
3. `phase_06_genetic_diversity.png`: Standard deviation decay showing how diversity narrows as selection locks onto optimal parameters.
4. `phase_06_multiseed_reproducibility.png`: Multi-seed experimental reproducibility across Seeds 42, 100, 777.

## 💡 Why This Isn't Enough (Bridge to Phase 07)

We now have beautiful charts proving that our agents are evolving perfectly. But there's a fatal flaw in our creature design: their genome is just 6 fixed sliders. A slider can't make conditional, split-second decisions. If a tiger is right in front of a piece of grass, a fixed "food attraction" slider will drive the goat straight into the predator's mouth. To make complex, conditional decisions ("dodge the tiger *while* going for the grass"), you need a brain with connected neurons. Phase 07 introduces Neural Networks.
