# Phase 03: Objective Functions & Reward Hacking (Goodhart's Law)

> *«In machine learning, an algorithm optimizes the exact scoreboard you write, not the intention inside your head. When a metric becomes the target, it ceases to be a good metric.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

To select the best agents, we must define a **Fitness Function / Objective Function**:
$$\text{Fitness} = \mathcal{F}(\text{Agent's Performance History})$$

However, machine learning systems are ruthlessly literal. If your scoreboard has a mathematical loophole, the optimizer will exploit it rather than learning what you intended. This is known as **Goodhart's Law** or **Reward Hacking**:

* **If you reward only Lifespan**: The algorithm invents *The Lazy Goat*—staying completely motionless in a safe corner, burning zero energy to live forever without ever doing work!
* **If you reward only Speed**: The algorithm rewards *The Suicidal Sprinter*—running blindly into walls and tigers.
* **The Solution**: A balanced **Composite Fitness Function** that combines foraging, exploration, and survival penalties.

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a clean template showing how different objective functions score the exact same agent behaviors differently:

```python
class GenericFitnessEvaluator:
    """Demonstrates how different objective functions create reward hacking."""
    
    @staticmethod
    def fitness_food_only(metrics: dict) -> float:
        return float(metrics["food_eaten"] * 50.0)
        
    @staticmethod
    def fitness_survival_only(metrics: dict) -> float:
        # Loophole: Rewards doing nothing to preserve lifespan!
        return float(metrics["lifespan"] * 1.0)
        
    @staticmethod
    def fitness_composite(metrics: dict) -> float:
        # Balanced objective function
        score = (30.0 * metrics["food_eaten"]) + (0.1 * metrics["lifespan"])
        if metrics["died_by_predator"]:
            score -= 60.0
        return max(0.0, score)

# Test 3 different agent behavioral outcomes:
lazy_goat = {"food_eaten": 0, "lifespan": 500, "died_by_predator": False}
reckless_sprinter = {"food_eaten": 3, "lifespan": 80, "died_by_predator": True}
smart_forager = {"food_eaten": 5, "lifespan": 450, "died_by_predator": False}

print("SURVIVAL-ONLY SCORE (Hacked):")
print("  Lazy Goat:", GenericFitnessEvaluator.fitness_survival_only(lazy_goat))          # 500.0 (Wins!)
print("  Smart Forager:", GenericFitnessEvaluator.fitness_survival_only(smart_forager))  # 450.0

print("\nCOMPOSITE SCORE (Balanced):")
print("  Lazy Goat:", GenericFitnessEvaluator.fitness_composite(lazy_goat))              # 50.0
print("  Reckless Sprinter:", GenericFitnessEvaluator.fitness_composite(reckless_sprinter)) # 38.0
print("  Smart Forager:", GenericFitnessEvaluator.fitness_composite(smart_forager))      # 195.0 (Wins!)
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`fitness_functions.py`](./fitness_functions.py) | `FitnessFoodOnly`, `FitnessSurvivalOnly`, `FitnessSpeedOnly`, `FitnessComposite` | Implements 4 distinct mathematical scoring policies. |
| [`evaluator.py`](./evaluator.py) | `MultiSeedEvaluator` | Runs agents across multiple random seeds to eliminate lucky spawn noise and measure true average fitness. |
| [`run_fitness_experiments.py`](./run_fitness_experiments.py) | `main()` | Generates the standardized **Reward Hacking Benchmark Matrix**. |

### The Balanced Composite Formula:
$$\mathcal{F}_{\text{composite}} = (30 \times N_{\text{food}}) + (0.1 \times T_{\text{life}}) + (0.01 \times D_{\text{dist}}) - (60 \times \mathbb{I}_{\text{predator}})$$

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_03_fitness
python run_fitness_experiments.py
```

### The Reward Hacking Benchmark Matrix:
```
Archetype             | Food-Only Rank | Survival-Only Rank | Speed-Only Rank | Composite Rank
-----------------------------------------------------------------------------------------------
The Blind Sprinter    | #4             | #4                 | #1 (Hacked 🏆)  | #4 (Eliminated)
The Lazy Survivor     | #3             | #1 (Hacked 🏆)     | #4              | #3
The Fearless Glutton  | #2             | #3                 | #3              | #2
The Far-Sighted Scout | #1 (🏆)        | #2                 | #2              | #1 (🏆 Champion)
```

### 💡 Core Takeaway:
* The definition of "Intelligence" depends entirely on your objective function.
* Goodhart's law is mathematically demonstrated: when only survival is rewarded, the lazy stationary creature wins.

## 💡 Why This Isn't Enough (Bridge to Phase 04)

We now have a perfect, un-hackable scoreboard to rate our creatures. But measuring performance is not the same as *improving* it. A scoreboard just tells us who the winners and losers are; it doesn't do anything to actively eliminate the losers and promote the winners. For that, we need an automated judge: Phase 04 introduces Natural Selection.
