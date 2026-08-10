# Phase 02: Parameter Spaces, Genomes & Archetypes

> *«What if we stopped wandering blindly and instead gave our creatures a control panel? By wiring up six simple sliders, we can create reckless sprinters, paranoid cowards, and everything in between.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

In machine learning, an agent's behavior is driven by **parameters** (often called "weights" or, in our case, a "genome").

Think of these parameters as physical dials on a control panel. If you crank up the `Vision` dial, the creature can see food from a mile away. If you crank up the `Speed` dial, it moves like a rocket. By tweaking just 6 continuous dials (from 0.0 to 1.0), you can spawn wildly different creatures: a blind, fearless sprinter behaves nothing like a slow, far-sighted scout.

**But why not just turn all the dials to 1.0?** 
Because of the No Free Lunch principle! If parameters had no cost, the optimal agent would just be infinite in every direction. In the real world—and in ML regularization—**every parameter has a cost**. 
* **High Speed** burns energy quadratically ($E \propto v^2$). 
* **Wide Eyesight** carries a constant metabolic tax. 
An agent must trade off these costs to survive.

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a clean, minimal template showing how to define a continuous parameter vector, map normalized genes to physical attributes, and compute metabolic cost:

```python
import numpy as np

class GenericGenome:
    """Encapsulates a normalized parameter vector g in [0, 1]^d."""
    
    def __init__(self, gene_vector: np.ndarray):
        self.genes = np.clip(np.array(gene_vector, dtype=np.float32), 0.0, 1.0)
        
    @classmethod
    def random(cls, dimension: int = 6):
        return cls(np.random.uniform(0.0, 1.0, size=dimension))
        
    def decode(self, min_val: float, max_val: float, gene_idx: int) -> float:
        """Linearly maps a gene from [0, 1] to [min_val, max_val]."""
        return min_val + self.genes[gene_idx] * (max_val - min_val)

# Example: Decode 3 physical attributes
genome = GenericGenome([0.8, 0.2, 0.9])
speed = genome.decode(min_val=1.0, max_val=5.0, gene_idx=0)        # 4.2 px/step
vision = genome.decode(min_val=30.0, max_val=200.0, gene_idx=1)    # 64.0 px radius
fear = genome.decode(min_val=0.0, max_val=1.0, gene_idx=2)         # 0.9 fear multiplier

# Quadratic metabolic cost function
energy_burn_per_step = 0.05 + 0.03 * (speed ** 2) + 0.001 * vision
print(f"Speed: {speed:.1f} | Vision: {vision:.1f} | Energy Cost/Step: {energy_burn_per_step:.3f}")
```

---

## 3. 🐐 How Our Project Code Works

In our repository, the 6D continuous genome is mapped to sensory perception and steering physics:

$$\mathbf{g} = [g_{\text{speed}}, g_{\text{turn}}, g_{\text{vision}}, g_{\text{attraction}}, g_{\text{fear}}, g_{\text{efficiency}}] \in [0, 1]^6$$

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`genome.py`](./genome.py) | `Genome` | Defines the 6D parameter vector, linear attribute decoding, mutation, and the metabolic cost formula: $\Delta E = E_{\text{base}} + c_v \frac{v^2}{\eta} + c_r r_{\text{vision}}$. |
| [`creature.py`](./creature.py) | `Creature` | Uses dual raycast sensors to detect nearest food and predators, computing steering forces: $\text{turn} = w_{\text{food}} \theta_{\text{food}} - w_{\text{fear}} \theta_{\text{predator}}$. |
| [`predator.py`](./predator.py) | `Predator` | Active hunting entity that locks onto the closest creature within its vision cone. |
| [`world_p2.py`](./world_p2.py) | `WorldP2` | Enhanced Pygame visualizer rendering sensory circles and telemetry cards. |
| [`run_genome_comparison.py`](./run_genome_comparison.py) | `main()` | Benchmarks 4 distinct hand-crafted archetypes against each other. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_02_genomes
python run_genome_comparison.py
```

### The 4 Archetypes Tested:
1. 🏃 **The Blind Sprinter** ($g = [1.0, 0.8, 0.0, 1.0, 0.0, 0.3]$): Fast, zero vision; burns out rapidly.
2. 🦅 **The Far-Sighted Scout** ($g = [0.4, 0.9, 1.0, 0.8, 0.8, 0.8]$): Moderate speed, vast eyesight; reliably spots food and early threats.
3. 🍖 **The Fearless Glutton** ($g = [0.7, 0.6, 0.7, 1.0, 0.0, 0.5]$): Greedy food hunter with zero fear of predators; quickly gets eaten.
4. 🛡️ **The Paranoid Survivor** ($g = [0.5, 0.9, 0.9, 0.3, 1.0, 0.9]$): High fear and efficiency; drops everything to flee from tigers.

### Expected Telemetry Output:
```
Archetype             | Lifespan (steps) | Food Eaten | Cause of Death
----------------------------------------------------------------------
The Blind Sprinter    | 92               | 0          | Starvation (Energy Exhausted)
The Fearless Glutton  | 145              | 3          | Eaten by Predator
The Paranoid Survivor | 500 (Max)        | 2          | Survived Episode
The Far-Sighted Scout | 500 (Max)        | 6          | Survived Episode (Top Performer)
```
*(Press **`V`** inside the Pygame window to toggle sensory eyesight circles on/off).*

## 💡 Why This Isn't Enough (Bridge to Phase 03)

Having 6 dials to control behavior is fantastic, but it introduces a new problem: how do we know *which* combination of dials is the best? We can watch them run around, but "looking good" isn't a metric a computer can optimize. We need a strict mathematical scoreboard to judge their performance. Phase 03 introduces the Fitness Function.
