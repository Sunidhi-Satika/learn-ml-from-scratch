# Phase 09: Generalization & Overfitting (Testing in Unseen Worlds)

> *«If a student memorizes last year's practice test, they score 100% on the practice test, but fail the real exam. In this phase, we drop our champion goat into strange, unseen worlds to see if it learned true intelligence or merely overfitted.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

In machine learning, models are trained on a **Training Set** and evaluated on an unseen **Test Set**. 

$$\text{Generalization Gap} = \text{Performance}(\text{Training World}) - \text{Mean Performance}(\text{Test Worlds})$$

* **Overfitting (Memorization)**: The agent memorizes the exact quirks of World A, but fails completely when dropped into World B.
* **Generalization (True Intelligence)**: The agent learns robust spatial principles (*"steer toward green, keep 80px buffer from red, avoid corners"*) that succeed anywhere!

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a clean, minimal evaluation harness that tests a trained model across multiple unseen datasets or environments to measure the Generalization Gap:

```python
import numpy as np

class GenericGeneralizationHarness:
    """Evaluates an agent on Training vs Multiple Unseen Test Environments."""
    
    def __init__(self, train_env_fn, test_env_fns: dict):
        self.train_fn = train_env_fn
        self.test_fns = test_env_fns
        
    def evaluate_model(self, model, num_trials=5):
        # 1. Evaluate on Training Environment
        train_scores = [self.train_fn(model, seed=s) for s in range(num_trials)]
        train_mean = float(np.mean(train_scores))
        
        # 2. Evaluate on Test Environments
        test_means = {}
        for name, env_fn in self.test_fns.items():
            scores = [env_fn(model, seed=s) for s in range(num_trials)]
            test_means[name] = float(np.mean(scores))
            
        mean_test = float(np.mean(list(test_means.values())))
        gen_gap = train_mean - mean_test
        overfitting_ratio = (gen_gap / train_mean) * 100.0 if train_mean > 0 else 0.0
        
        return {
            "train_score": train_mean,
            "test_scores": test_means,
            "mean_test_score": mean_test,
            "generalization_gap": gen_gap,
            "overfitting_ratio_pct": overfitting_ratio,
        }

# Mock evaluation:
mock_train = lambda m, seed: 100.0 + np.random.randn() * 5
mock_tests = {
    "Novel Test Set A": lambda m, seed: 85.0 + np.random.randn() * 5,
    "Novel Test Set B": lambda m, seed: 75.0 + np.random.randn() * 5,
}

harness = GenericGeneralizationHarness(mock_train, mock_tests)
report = harness.evaluate_model(model=None)
print(f"Train Score: {report['train_score']:.1f}")
print(f"Mean Test Score: {report['mean_test_score']:.1f}")
print(f"Generalization Gap: {report['generalization_gap']:.1f} points ({report['overfitting_ratio_pct']:.1f}% Overfitting)")
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`world_environments.py`](./world_environments.py) | `get_world_environments()`, `EnvironmentConfig` | Generates 4 distinct worlds: **Meadow** (Train), **Tiger Den** (5 fast tigers), **Barren Desert** (10 sparse grass), and **Labyrinth** (interior barrier walls). |
| [`generalization_benchmark.py`](./generalization_benchmark.py) | `main()` | Automated benchmark evaluating the Evolved Champion Brain vs Hand-Tuned Brain vs Random Brain across all 4 worlds over 5 seeds. |
| [`run_generalization_demo.py`](./run_generalization_demo.py) | `GeneralizationDemoApp` | Interactive Pygame arena allowing live switching between worlds `[1, 2, 3, 4]` and brains `[B]`. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_09_generalization

# 1. Run Automated 4-World Benchmark:
python generalization_benchmark.py

# 2. Interactive World-Switcher Demo (Pygame):
python run_generalization_demo.py
```

### Empirical 4-World Benchmark Results:
```
Brain Architecture       | 1. Meadow (Train) | 2. Tiger Den (5 Tigers) | 3. Desert (Sparse) | 4. Labyrinth (Walls)
-------------------------------------------------------------------------------------------------------------------
Evolved Champion Brain   | 324.5 ± 240.9     | 104.9 ± 120.6           | 323.8 ± 224.4      | 296.0 ± 240.9
Hand-Tuned Brain         | 279.0 ± 218.8     |  62.6 ± 66.7            | 388.0 ± 166.1      | 271.0 ± 109.8
Random Brain             |  11.9 ± 18.4      |   0.0 ± 0.0             |  42.1 ± 47.5       |   9.2 ± 15.8
```

### 📐 Generalization Gap & Overfitting Analysis:
* **Training World Fitness (Meadow)**: $324.5$
* **Mean Test Worlds Fitness**: $241.6$
* **Generalization Gap ($\text{Train} - \text{Test}$)**: **$82.9\text{ points}$**
* **Overfitting Ratio**: **$25.6\%$** $\implies$ **Verdict: HIGH GENERALIZATION!**
*(Exported chart: [`plots/phase_09_generalization_benchmark.png`](../plots/phase_09_generalization_benchmark.png))*

---

## 💡 Why This Isn't Enough (Bridge to Phase 10)

Our custom Pygame world is a brilliant sandbox, but it exists in total isolation—no other AI system in the world can plug into it natively. If we want to share our evolved goat brain, test it with standard ML tools, or compare it against state-of-the-art algorithms, we need a universal interface. In Phase 10, we will wrap our custom world in the global Gymnasium standard.
