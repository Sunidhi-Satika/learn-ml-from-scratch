# Phase 01: Simulation World & The Random Baseline

> *«Imagine you're dropped into a dark forest with no eyes, no ears, and no memory. You just stumble around blindly until you starve. Before we can build an intelligent agent, we must simulate exactly what complete ignorance looks like.»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

Imagine you just finished coding your very first AI creature, and after running the simulation, it collects exactly 3 pieces of grass. 

Is that a brilliant success, or a total failure? 

If you have no baseline, you have no idea. 
* If a creature wandering completely at random accidentally bumps into **1 piece** of grass, then your AI's score of 3 is a great improvement!
* If a random wanderer bumps into **10 pieces**, then your AI is actively worse than doing nothing at all.

In machine learning, every learning algorithm needs a **ground truth baseline**. In this phase, we create ours: the **Random Walk** (Brownian Motion). Our creatures wander around blindly without memory or sensors. By measuring how many grass pieces a random wanderer collects and how fast it gets eaten by tigers, we establish the absolute **minimum score to beat** in all future phases.

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Simulation)

Here is a minimal, standalone generic template for building a 2D physics simulation environment with random agents in pure Python/NumPy:

```python
import numpy as np

class Generic2DSimulation:
    """A minimal discrete-time 2D simulation loop."""
    
    def __init__(self, num_agents=10, num_food=20, arena_size=(500, 500)):
        self.arena_size = arena_size
        self.agents = np.random.uniform([0, 0], arena_size, size=(num_agents, 2))
        self.food = np.random.uniform([0, 0], arena_size, size=(num_food, 2))
        self.energy = np.full(num_agents, 100.0)
        
    def step(self):
        # 1. Random Action (Brownian motion)
        actions = np.random.uniform(-2.0, 2.0, size=self.agents.shape)
        self.agents += actions
        
        # 2. Boundary Clamping
        self.agents[:, 0] = np.clip(self.agents[:, 0], 0, self.arena_size[0])
        self.agents[:, 1] = np.clip(self.agents[:, 1], 1, self.arena_size[1])
        
        # 3. Energy Decay
        self.energy -= 0.1
        
        # 4. Check Food Collisions
        for i, agent_pos in enumerate(self.agents):
            dists = np.linalg.norm(self.food - agent_pos, axis=1)
            eaten = np.where(dists < 10.0)[0]
            if len(eaten) > 0:
                self.energy[i] += 40.0 * len(eaten)
                # Respawn eaten food
                self.food[eaten] = np.random.uniform([0, 0], self.arena_size, size=(len(eaten), 2))

# Run 100 steps of random baseline:
sim = Generic2DSimulation()
for t in range(100):
    sim.step()
print("Random Agent Energies after 100 steps:", sim.energy)
```

---

## 3. 🐐 How Our Project Code Works

In our repository, the simulation is structured across modular files:

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`world.py`](./world.py) | `SimpleWorld` | Manages the arena ($800 \times 600$), spawns food and predators, updates physics, handles boundary bouncing, and renders via Pygame. |
| [`run_random_agents.py`](./run_random_agents.py) | `main()` | Instantiates 10 random creatures and runs the simulation loop, logging telemetry to the console. |

### The Physics Rules:
1. **Kinematics**: Each step, a random heading change $\Delta \theta \in [-\frac{\pi}{4}, \frac{\pi}{4}]$ is applied.
2. **Energy Burn**: Energy burns constantly ($E_{t+1} = E_t - 0.1$). When $E \le 0$, the creature starves.
3. **Food Consumption**: Colliding within $12\text{px}$ of grass grants $+40\text{ energy}$.
4. **Predator Danger**: Wandering predators move at constant speed; colliding within $15\text{px}$ causes instant death.

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_01_world
python run_random_agents.py
```

### Expected Output:
* A Pygame window opens showing 10 blue creatures wandering randomly, green grass dots, and 2 wandering red predators.
* The terminal logs step-by-step telemetry:
```
Step   50: 10/10 Alive | Total Food Eaten: 3 | Avg Energy: 78.4
Step  150:  7/10 Alive | Total Food Eaten: 7 | Avg Energy: 45.1
Step  300:  2/10 Alive | Total Food Eaten: 9 | Avg Energy: 12.0
Step  420:  0/10 Alive | Total Food Eaten: 11 | All creatures perished!
```

### 💡 Baseline Metric to Beat:
* **Average Food Eaten by Random Agent**: $\approx 0.8 - 1.2\text{ food pieces}$ before starvation or predator mortality.

## 💡 Why This Isn't Enough (Bridge to Phase 02)

Right now, our random wanderers are completely fixed. They have no control dials, no internal settings, and absolutely no way to get smarter over time. If a goat is too slow, it can't speed up. To make a creature that can learn, we first need to give it "levers" that we can pull to change its behavior. Phase 02 introduces exactly that: the Genome.
