# 🌿🐐🐅 Evolving Intelligence: Learn Machine Learning from Scratch

> *«Forget abstract formulas for a moment. Imagine a small 2D field. There is grass to eat, hungry tigers roaming around, and little goats trying to survive. How can a machine figure out how to stay alive without us programming the rules?»*

Welcome to **Evolving Intelligence**—a hands-on, zero-jargon journey into Machine Learning. 

Instead of starting with dry textbook proofs, we start with a simple ecosystem simulation: **Tigers, Goats, and Grass**. Step-by-step, we watch dumb random wanderers evolve into smart, self-directed agents with artificial brains, learning the fundamental building blocks of AI through direct visual intuition.

---

## 🎮 The Story So Far: The Evolution of a Goat

```
   🌿 GRASS (Food)            🐐 GOAT (Agent)           🐅 TIGER (Predator)
  Energy Source (+40)       Tries to survive & eat      Lethal Danger (Kills on touch)
```

```
Stage 1: A Dumb Physics World
Goats wander completely at random (Brownian motion). They bump into walls, 
find grass by sheer accident, and get eaten easily by tigers.
        │
        ▼
Stage 2: Giving Goats Physical Sliders (Genomes)
We give each goat 6 genetic dials: Speed, Turning Agility, Eyesight Distance, 
Grass Attraction, Tiger Fear, and Energy Efficiency.
        │
        ▼
Stage 3: Defining "Success" & Finding Cheat Codes (Fitness & Reward Hacking)
We score goats to see who did best. We discover "Reward Hacking"—a lazy goat 
realizes that sitting completely still in a corner uses zero energy and lives forever!
        │
        ▼
Stage 4: Survival of the Fittest (Natural Selection)
Goats that get eaten by tigers or starve are eliminated. The top 25% surviving 
goats get to pass their family lineage to the next generation.
        │
        ▼
Stage 5: Baby Goats & Mutations (Genetic Algorithms)
Mother and Father goat genes are combined (Crossover), and baby goats are born 
with slight random variations (Mutation), breaking the stagnation barrier!
        │
        ▼
Stage 6: The Statistical Dashboard (Measuring Evolution)
We plot charts showing how natural selection systematically drove goat eyesight 
and speed upwards while weeding out careless genes.
        │
        ▼
Stage 7: Giving Goats a Brain (Artificial Neural Networks)
Fixed sliders hit a wall. To dodge a tiger while grabbing grass behind it, 
the goat needs a mini-brain made of connected volume knobs that maps its senses to its legs!
        │
        ▼
Stage 8: Evolving whole neural brains (Neuroevolution)
Setting 90 dials by hand is impossible. We drop random brains into the wild and 
let Natural Selection breed coordinated spatial intelligence on its own!
        │
        ▼
Stage 9: Testing in unseen worlds (Generalization)
Our goat survived the training arena—but did it learn true intelligence or just 
memorize grass spots? We drop it in strange new worlds to find out.
        │
        ▼
Stage 10: Standardising the interface (Gymnasium)
To share our goat with the world, we wrap our custom game in the global Gymnasium 
standard. Now our brain can plug into any simulation on Earth.
        │
        ▼
Stage 11: Measuring wrongness precisely (Loss Functions & Supervised Learning)
Waiting until death to score a goat is too slow. We need a teacher to correct 
every single step—and that starts with mathematically defining how wrong a step was.
        │
        ▼
Stage 12: Using math instead of luck (Gradient Descent)
Evolution relied on random mutations. We switch to calculus, finding the exact 
mathematical slope that rolls our brain dials perfectly downhill towards zero errors!
        │
        ▼
Stage 13: The Chain Rule & Backpropagation (Autograd from Scratch)
Signals flow backwards across layers using multivariable chain rule derivatives, 
tuning all 90 synaptic weights in a single mathematical sweep!
        │
        ▼
Stage 14: Modern PyTorch Transition (Industry Deep Learning)
Rebuilding our neural brain with PyTorch tensors, DataLoaders, and the Adam optimizer!
        │
        ▼
Stage 15: Reinforcement Learning & The Return of Free Will (Markov Decision Processes)
No more human teacher! The goat enters a discrete world to discover delayed rewards, 
discounted future grass, and optimal Bellman dynamic programming.
        │
        ▼
Stage 16: Learning in the Dark (Tabular Q-Learning)
With no map of the world, our goat uses Temporal Difference learning to maintain 
a mental lookup notebook of survival Q-values across all actions.
        │
        ▼
Stage 17: Deep Reinforcement Learning (Deep Q-Networks / DQN)
Lookup tables fail in continuous worlds. We give our goat a PyTorch Neural Brain, 
an Experience Replay Memory Bank (Hippocampus), and a Frozen Target Network!
        │
        ▼
Stage 18: The Grand ML Tournament & Showdown (The Grand Finale)
All 5 generations of Artificial Intelligence enter the same living savanna simultaneously 
for the ultimate 50-seed survival tournament!
```

---

## 🧭 The One Big Machine Learning Loop

Every single AI model in the world—from a simple line fit to ChatGPT—follows this exact same loop:

```
            PARAMETERS (The Dials inside the Goat)
                     │
                     ▼
             MODEL / BRAIN (How the Goat thinks)
                     │
                     ▼
EYES (Sensors) ──► BEHAVIOUR (Steering & Running)
                     │
                     ▼
           MEASUREMENT (Fitness / Reward / Loss)
                     │
                     ▼
             OPTIMIZER (Evolution / Gradient Descent)
                     │
                     ▼
           UPDATED PARAMETERS (Smarter Dials)
                     │
                     └──────────────↺ Repeat!
```

* In **Evolution**: The measurement is *Fitness*, and the optimizer is *Natural Selection + Mutation*.
* In **Supervised Learning**: The measurement is *Prediction Error (Loss)*, and the optimizer is *Calculus & Gradients*.
* In **Reinforcement Learning**: The measurement is *Game Reward*, and the optimizer is *Learning from Trial-and-Error (Q-Learning)*.

---

## 🗺️ Project Roadmap

| Phase | What We Build | What It Teaches in Plain English |
| :--- | :--- | :--- |
| **Phase 01** | [`phase_01_world/`](./phase_01_world) | **The 2D World**: Grass, Tigers, Goats, physics boundaries, energy drain. |
| **Phase 02** | [`phase_02_genomes/`](./phase_02_genomes) | **Parameter Sliders**: Speed vs. eyesight vs. stamina tradeoffs. |
| **Phase 03** | [`phase_03_fitness/`](./phase_03_fitness) | **Scoreboards & Loopholes**: Why algorithms exploit whatever score you set. |
| **Phase 04** | [`phase_04_evolution/`](./phase_04_evolution) | **Natural Selection**: Elite survival and family lineage tracking. |
| **Phase 05** | [`phase_05_crossover_mutation/`](./phase_05_crossover_mutation) | **Genetic Algorithms**: Breeding champions & finding new superpowers. |
| **Phase 06** | [`phase_06_statistics_viz/`](./phase_06_statistics_viz) | **Measurement Charts**: Plotting fitness and trait evolution over time. |
| **Phase 07** | [`phase_07_neural_networks/`](./phase_07_neural_networks) | **Artificial Neural Networks**: Turning sensory eyes into motor leg actions. |
| **Phase 08** | [`phase_08_neuroevolution/`](./phase_08_neuroevolution) | **Neuroevolution**: Evolving whole neural brains using natural selection. |
| **Phase 09** | [`phase_09_generalization/`](./phase_09_generalization) | **Overfitting**: When a smart goat fails in a brand-new forest. |
| **Phase 10** | [`phase_10_env_interfaces/`](./phase_10_env_interfaces) | **Standard Adapters**: Connecting brains to any game or simulation. |
| **Phase 11** | [`phase_11_loss_functions/`](./phase_11_loss_functions) | **Loss Functions**: Measuring exactly how wrong a prediction was. |
| **Phase 12** | [`phase_12_gradient_descent/`](./phase_12_gradient_descent) | **Gradients**: Using math instead of random luck to tune the brain knobs. |
| **Phase 13** | [`phase_13_backpropagation/`](./phase_13_backpropagation) | **Backpropagation**: How signals flow backwards to tune millions of dials. |
| **Phase 14** | [`phase_14_pytorch/`](./phase_14_pytorch) | **PyTorch Transition**: Replacing scratch code with industry tools. |
| **Phase 15** | [`phase_15_reinforcement_learning/`](./phase_15_reinforcement_learning) | **Reinforcement Learning**: Rewards, delayed payoffs, and consequences. |
| **Phase 16** | [`phase_16_q_learning/`](./phase_16_q_learning) | **Q-Learning**: Remembering what worked in every situation. |
| **Phase 17** | [`phase_17_deep_rl/`](./phase_17_deep_rl) | **Deep Q-Networks (DQN)**: Combining Neural Networks with RL. |
| **Phase 18** | [`phase_18_comparisons/`](./phase_18_comparisons) | **The Grand Benchmark**: Evolution vs. Deep RL on the same arena. |

---

## 🚀 Quickstart

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Watch the Genetic Algorithm in Action**:
   ```bash
   python phase_05_crossover_mutation/run_ga_experiments.py --interactive
   ```
3. **Watch Gradient Descent Tuning a Brain**:
   ```bash
   python phase_12_gradient_descent/gradient_descent.py
   ```
4. **Watch the Continuous Deep RL (DQN) Savanna Arena**:
   ```bash
   python phase_17_deep_rl/continuous_dqn_arena.py
   ```
5. **Launch the Grand Multi-Goat Living Showdown (All AI Generations on 1 Field)**:
   ```bash
   python phase_18_comparisons/grand_savanna_showdown.py
   ```
6. **View the Publication Plots**:
   Check out the images generated in the [`plots/`](./plots) directory!
