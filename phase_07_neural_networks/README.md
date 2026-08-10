# Phase 07: Neural Networks from Scratch (The 90-Knob Brain)

> *«Instead of handcrafting rigid decision formulas, we give the goat an artificial brain made of 90 volume knobs that maps its senses directly to its leg muscles!»*

---

## 1. 💡 The Core Machine Learning Concept (Intuition)

A **Multi-Layer Perceptron (MLP)** / Artificial Neural Network (ANN) is a **Universal Function Approximator**:
$$\mathbf{y} = f_{\mathbf{\Theta}}(\mathbf{x})$$

Where $\mathbf{x} \in \mathbb{R}^8$ is the sensory input vector, $\mathbf{y} \in \mathbb{R}^2$ is the motor action vector, and $\mathbf{\Theta}$ is a collection of tunable weights and biases (volume knobs).

### The Math of a Single Neuron:
$$z = \mathbf{w}^T \mathbf{x} + b = \sum_{i=1}^n w_i x_i + b, \quad a = \sigma(z)$$

1. **Weights ($\mathbf{W}$)**: Synaptic connection strengths (positive = excitatory, negative = inhibitory).
2. **Bias ($b$)**: The default firing threshold of the neuron.
3. **Activation Functions ($\sigma$)**:
   * **`ReLU(z) = max(0, z)`**: One-way nerve valve (passes positive signals, blocks negative signals). Gives networks the power to learn non-linear `IF/ELSE` logic.
   * **`Tanh(z)`**: Squashes numbers smoothly into $[-1.0, +1.0]$ (Motor Steering).
   * **`Sigmoid(z)`**: Squashes numbers into $[0.0, 1.0]$ (Motor Throttle / Speed).

---

## 2. 🧱 Generic Minimal Code Pattern (Reusable in Any Project)

Here is a complete, standalone Multi-Layer Perceptron in pure NumPy with forward propagation and flat parameter vector serialization:

```python
import numpy as np

class GenericMLP:
    """A minimal 2-layer Neural Network in pure NumPy."""
    
    def __init__(self, in_dim=8, hidden_dim=8, out_dim=2):
        # He initialization for ReLU
        self.w1 = np.random.randn(hidden_dim, in_dim) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hidden_dim)
        self.w2 = np.random.randn(out_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(out_dim)
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        # 1. Hidden layer with ReLU: h = max(0, W1*x + b1)
        z1 = np.dot(self.w1, x) + self.b1
        h1 = np.maximum(0.0, z1)
        
        # 2. Output layer with Tanh (Steer) & Sigmoid (Throttle)
        z2 = np.dot(self.w2, h1) + self.b2
        steer = np.tanh(z2[0])
        throttle = 1.0 / (1.0 + np.exp(-np.clip(z2[1], -15.0, 15.0)))
        return np.array([steer, throttle])
        
    def get_params_flat(self) -> np.ndarray:
        """Flattens all weights & biases into a 1D vector (genome)."""
        return np.concatenate([self.w1.flatten(), self.b1.flatten(), self.w2.flatten(), self.b2.flatten()])
        
    def set_params_flat(self, vec: np.ndarray):
        """Unpacks a 1D vector back into weight & bias matrices."""
        idx = 0
        s_w1 = self.w1.size; self.w1 = vec[idx : idx + s_w1].reshape(self.w1.shape); idx += s_w1
        s_b1 = self.b1.size; self.b1 = vec[idx : idx + s_b1].copy(); idx += s_b1
        s_w2 = self.w2.size; self.w2 = vec[idx : idx + s_w2].reshape(self.w2.shape); idx += s_w2
        s_b2 = self.b2.size; self.b2 = vec[idx : idx + s_b2].copy()

# Test forward pass with random 8D sensory input:
brain = GenericMLP(8, 8, 2)
sensory_input = np.random.uniform(-1.0, 1.0, size=8)
actions = brain.forward(sensory_input)
print(f"Total Parameters: {len(brain.get_params_flat())}")  # 90
print(f"Actions -> Steering: {actions[0]:+.3f} | Throttle: {actions[1]:.3f}")
```

---

## 3. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`neural_net.py`](./neural_net.py) | `NeuralNet` | Pure NumPy MLP: 8 Sensory Inputs $\to$ 8 Hidden (ReLU) $\to$ 2 Outputs (Steering via Tanh, Throttle via Sigmoid). Exactly 90 tunable parameters. |
| [`neural_creature.py`](./neural_creature.py) | `NeuralCreature` | Autonomous agent entity that normalizes sensory states and actuates kinematics from neural forward passes. |
| [`inspect_brain.py`](./inspect_brain.py) | `BrainInspectorApp` | Split-screen visual app: drag the Goat, Grass, and Tiger with your mouse to watch 90 glowing synaptic wires and nerve nodes fire live! |
| [`PHASE_07_CONCEPTUAL_GUIDE.md`](./PHASE_07_CONCEPTUAL_GUIDE.md) | Document | First-principles guide explaining the Linear Collapse Theorem and brain architecture. |

---

## 4. 🔬 Step-by-Step Reproduction Guide

### Command:
```bash
cd phase_07_neural_networks
python inspect_brain.py
```

### Things to Test in the Inspector:
* 🖱️ **Drag with Mouse**: Drag the **Goat 🐐**, **Grass 🌿**, or **Tiger 🐅** and watch the synaptic wires glow brighter/dimmer as distances change!
* **Press `[1]`**: Scenario $\to$ *Juicy Grass Ahead*
* **Press `[2]`**: Scenario $\to$ *Tiger Ambush on Right* (Watch evasion neurons fire left!)
* **Press `[3]`**: Scenario $\to$ *Tiger Guarding Grass* (The dilemma)
* **Press `[4]`**: Scenario $\to$ *Starving Mode* (5% energy)
* **Press `[H]`**: Load the **Hand-Tuned Brain**
* **Press `[R]`**: Generate a **Random Untrained Brain** (90 random knobs)

---

## 💡 Why This Isn't Enough (Bridge to Phase 08)

We now have a brain with 90 knobs, but we have absolutely no idea what values those knobs should be set to! Setting 90 dials by hand to magically weave complex survival logic is a hopeless task. We need an automated process—and the obvious first idea is to use the exact same tool we already have: Genetic Algorithms. Phase 08 will show you how to evolve an entire neural brain from random noise!
