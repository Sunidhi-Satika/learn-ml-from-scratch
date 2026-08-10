# Phase 16: Tabular Q-Learning (Model-Free RL & Temporal Difference Learning)

> *«In Phase 15, we solved the world using a God's Eye View map containing all transition probabilities. But a wild goat born in a dark forest has no map. It must explore blind, get bitten by tigers, taste grass, and record what worked in a mental notebook called the Q-Table!»*

---

## 1. 💡 The Core Machine Learning Concept (The Intuition)

```
 ┌────────────────────────────────────────────────────────────────────────┐
 │ MODEL-BASED RL (Phase 15: The Architect with a Blueprint)             │
 │ The agent is given exact math: P(s'|s,a) and R(s,a,s') in advance.     │
 │ Solves the world offline using Bellman Dynamic Programming.            │
 └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │ MODEL-FREE RL (Phase 16: The Blind Explorer in the Dark)               │
 │ The agent has NO map and NO equations.                                 │
 │ It takes an action, experiences reality (s, a, r, s'), and updates its │
 │ mental notebook (Q-Table) using Temporal Difference (TD) Learning!     │
 └────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 📓 The Q-Table & Temporal Difference (TD) Learning

### The Q-Table: The Goat's Mental Notebook
Our goat maintains a 2D table of shape $(|\mathcal{S}|, |\mathcal{A}|) = (36\text{ tiles}, 4\text{ actions})$:

$$Q(s, a) = \text{Total expected discounted future grass if I am on tile } s \text{ and take action } a$$

```
 State (Tile)   │  ↑ UP   │  → RIGHT  │  ↓ DOWN  │  ← LEFT
────────────────┼─────────┼───────────┼──────────┼─────────
 (0, 0) Start   │  +18.2  │   +19.9   │  +17.5   │  +16.1
 (1, 2) Danger  │  +11.5  │   +19.7   │  -48.2 🐅│  +13.8
 (4, 5) Near    │  +28.4  │   +30.1   │  +39.4 🌿│  +32.0
```

---

### The Temporal Difference (TD) Update Rule:
Every time the goat takes a step and experiences $(s_t, a_t, r_t, s_{t+1})$:

$$\delta_t = \underbrace{\left[ r_t + \gamma \max_{a'} Q(s_{t+1}, a') \right]}_{\text{TD Target: Immediate Reality + Best Promise of Tomorrow}} - \underbrace{Q(s_t, a_t)}_{\text{Old Guess}}$$

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \cdot \delta_t$$

* **$\delta_t$ (TD Error)**: The surprise factor! How much better or worse was reality compared to what the goat expected?
* **$\alpha = 0.15$ (Learning Rate)**: How much the goat adjusts its notebook based on this single experience.
* **$\gamma = 0.95$ (Discount Factor)**: The goat's patience dial for future rewards.

---

## 3. 🎲 Exploration vs Exploitation ($\epsilon$-Greedy Policy)

```
  YOUNG CURIOUS KID (Early Episodes)         WISE EXPERIENCED ADULT (Late Episodes)
  ε = 1.00 (100% Random Exploration)   ──►   ε = 0.05 (95% Exploitation / Mastery)
  Explores every nook and cranny,            Follows the optimal learned highway around
  mapping out tiger dens and grass spots!    the tiger straight to the feast!
```

### The 3 Exploration Strategies:
1. 🔴 **Pure Greedy ($\epsilon = 0.0$)**: The goat only does what it already knows. Takes sub-optimal 21-step detours because it never explored shorter paths.
2. 🟡 **Constant High Random ($\epsilon = 0.30$)**: Discovers grass quickly, but takes erratic random steps on $30\%$ of moves, frequently stumbling into tigers.
3. 🟢 **Decaying $\epsilon$-Greedy ($\epsilon: 1.0 \to 0.05$) 🥇**: The gold standard. Explores aggressively early on, decaying down to surgical precision.

---

## 4. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a complete, standalone 35-line Model-Free Q-Learning solver in pure NumPy:

```python
import numpy as np

class GenericQLearner:
    """Minimal Model-Free Tabular Q-Learning Agent."""
    
    def __init__(self, n_states=36, n_actions=4, lr=0.15, gamma=0.95):
        self.Q = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        
    def select_action(self, state, eps=0.1):
        if np.random.rand() < eps:
            return np.random.randint(self.Q.shape[1])
        return int(np.argmax(self.Q[state]))
        
    def update(self, s, a, r, next_s, done):
        target = r if done else (r + self.gamma * np.max(self.Q[next_s]))
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.lr * td_error
        return abs(td_error)

# Simple Training Loop:
agent = GenericQLearner(n_states=10, n_actions=2)
for episode in range(100):
    state = 0
    eps = max(0.05, 1.0 * (0.95 ** episode))
    while True:
        action = agent.select_action(state, eps)
        next_state = min(9, state + 1) if action == 1 else max(0, state - 1)
        reward = 10.0 if next_state == 9 else -0.1
        done = (next_state == 9)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        if done: break

print("Trained Q-Values for Goal State 9:\n", np.round(agent.Q, 2))
```

---

## 5. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`q_learning_agent.py`](./q_learning_agent.py) | `QLearningAgent` | Tabular Q-learning agent maintaining a $(36, 4)$ Q-table with $\epsilon$-greedy action selection and TD Bellman updates. |
| [`train_q_learning.py`](./train_q_learning.py) | `train_q_learning()` | 1,000-episode training pipeline with exponential $\epsilon$-decay ($1.0 \to 0.05$), logging telemetry and saving `checkpoints/tabular_q_table.npy`. |
| [`exploration_benchmark.py`](./exploration_benchmark.py) | `run_exploration_battle()` | Benchmarks Greedy vs Constant Random vs Decaying $\epsilon$-Greedy across 800 episodes and generates the 4-panel visualizer. |
| [`interactive_q_runner.py`](./interactive_q_runner.py) | `InteractiveQRunnerApp` | Interactive Pygame GridWorld arena displaying 4-way Q-values (`[Q]`) and policy decision arrows (`[P]`) live on screen. |

---

## 6. 🔬 Step-by-Step Reproduction Guide

### Commands:
```bash
cd phase_16_q_learning

# 1. Train Model-Free Q-Learning Agent (1,000 Episodes):
python train_q_learning.py

# 2. Run Exploration Strategy Benchmark & Generate 4-Panel Plot:
python exploration_benchmark.py

# 3. Interactive Pygame Q-Learning Arena:
python interactive_q_runner.py

# 4. Fast Headless Test:
python interactive_q_runner.py --headless
```

### 🏆 Empirical Results Summary:
```
Exploration Strategy        | Grass Success Rate | Lifetime Tiger Deaths | Late Path Length  | Behavior
-----------------------------------------------------------------------------------------------------------------
🔴 Pure Greedy (eps=0.0)    |   0.0%             |   0 deaths            | 100.0 (Timeout)   | Paralyzed at start tile
🟡 Constant Random (eps=0.3)|  94.0%             |  37 deaths 💥         |  19.2 steps       | Chaotic jitter into danger
🟢 Decaying eps (1.0->0.05) | 100.0% 🥇          |   0 in adulthood      |  13.9 steps 🥇     | Optimal geodesic highway
```

### 📈 Exported Publication Visualizations ([`plots/`](../plots)):
* [`plots/phase_16_q_learning_benchmark.png`](../plots/phase_16_q_learning_benchmark.png):
  * **Panel 1 (Learned Q-Policy)**: Learned Q-table matches the exact theoretical policy from Phase 15 without ever seeing the transition equations!
  * **Panel 2 (Learning Curves)**: Pure Greedy stays flat at 0, Constant Random wobbles with ongoing mistakes, and Decaying $\epsilon$-Greedy rises to a perfect $+40.0$ line.
  * **Panel 3 (Success vs Danger Mortality)**: Directly contrasts Grass Success vs Lifetime Tiger Encounters.
  * **Panel 4 (Path Efficiency)**: Contrasts Pure Greedy paralysis ($100$ step timeout), Constant Random wandering ($19.2$ steps), and Decaying $\epsilon$ mastery ($13.9$ steps).

---

## 💡 Why This Isn't Enough (Bridge to Phase 17)

Tabular Q-Learning is brilliant for a tiny $6 \times 6$ discrete grid ($36$ states $\times 4$ actions = $144$ entries in the notebook).

**The Fatal Limitation: The Curse of Dimensionality**:
* What if the goat lives in our continuous 2D Pygame physics world?
* Its senses are continuous real numbers:
  * $\text{Grass Distance} \in [0.0, 1.0]$ (Infinite possibilities!)
  * $\text{Grass Angle} \in [-1.0, 1.0]$ (Infinite possibilities!)
  * $\text{Tiger Distance} \in [0.0, 1.0]$
* To represent this in a lookup table, you would need billions of rows—and the goat would never visit the same exact state twice!

In **Phase 17: Deep Q-Networks (DQN / Deep RL)**, we throw away the lookup table and replace it with our **PyTorch Neural Network Brain (Function Approximator)**—allowing the goat to generalize from past experiences to infinite unseen situations!
