# Phase 14: Transitioning to PyTorch (Modern Autograd & Frameworks)

> *«In Phases 07–13, we built every single gear of the engine by hand: neuron math, loss surfaces, gradient descent, and backward chain-rule calculus in raw NumPy. Now that we understand what happens under the hood, writing manual derivative matrices for every new model is like coding in assembly when you have Python. Welcome to PyTorch!»*

---

## 1. 💡 The Core Machine Learning Concept (Supercharging the Goat's Brain)

### Packaging the Goat's Brain into an Industry Standard
In **Phase 07**, we built our goat's brain out of raw NumPy arrays. In **Phase 13**, we wrote 50 lines of backward chain-rule calculus to tune its 90 knobs.

Now, we package the exact same 90-knob architecture (8 Senses $\to$ 8 Hidden Nerves $\to$ 2 Motor Actions) into a sleek, modern **`torch.nn.Module`**.

**PyTorch** gives our goat 4 game-changing superpowers:
1. **`torch.Tensor`**: Runs the goat's thinking on CPU or GPU instantly.
2. **`torch.autograd`**: Builds the goat's computational thinking graph dynamically. Calling `loss.backward()` propagates error backward across all 90 knobs in one line!
3. **`torch.nn.Module`**: Reusable neural building blocks (`nn.Linear(8, 8)`, `nn.ReLU()`).
4. **`torch.optim` (Adam, RMSprop, Momentum)**: Supercharged optimizers that tune the goat's steering and throttle habits with human-level precision.

---

## 📜 The Rosetta Stone: NumPy vs PyTorch Cheat Sheet

| Goat Brain Operation | Pure NumPy (Phases 07–13) | PyTorch (Phase 14+) |
| :--- | :--- | :--- |
| **8 Sensory Inputs** | `x = np.array([...])` | `x = torch.tensor([...])` |
| **Synaptic Firing** | `Z = X @ W.T + b` | `Z = fc(X)` |
| **Calculate Blame** | `model.backward(Y_true)` (50 lines of math) | `loss.backward()` (1 line!) |
| **Tune 90 Brain Knobs**| `W -= alpha * grad_W` | `optimizer.step()` |
| **Reset Memory** | `grad = np.zeros_like(W)` | `optimizer.zero_grad()` |
| **Expert Foraging Batch**| `idx = np.random.choice(N, 250)` | `DataLoader(dataset, batch_size=250, shuffle=True)` |

---

## 2. ⚡ The 4 Modern Optimizers (Told Through the Goat's Learning Behavior)

```
 🔴 VANILLA SGD               🟡 SGD + MOMENTUM            🔵 RMSPROP                   🟢 ADAM (The Champion 🥇)
 Fixed step size. The goat    Heavy bowling ball: the      Automatic brake: goat slows  Combines Momentum + Adaptive
 oscillates and stagnates     goat builds momentum to      down during chaotic tiger    Brakes. Smashes steering
 in narrow grass ravines.     blast past minor bumps!      ambushes & speeds on grass.  error down to 0.0048!
```

### 1. Vanilla SGD (The Stiff Hiker)
$$\theta_{t+1} = \theta_t - \alpha g_t$$
* **How the goat behaves**: Takes rigid, constant-sized steps in the direction of the local slope. In narrow ravines (e.g. grass on one side, wall on the other), the goat bounces violently back and forth between canyon walls without making forward progress.

---

### 2. SGD with Momentum (The Heavy Runner)
$$v_{t+1} = \beta v_t + \alpha g_t, \qquad \theta_{t+1} = \theta_t - v_{t+1}$$
* **How the goat behaves**: The goat's learning acts like a heavy bowling ball. It remembers $90\%$ of its previous update velocity ($\beta = 0.90$). The left-right bouncing cancels out, while forward momentum down the valley accumulates rapidly, blasting right past minor distracting grass patches to escape dangerous zones!

---

### 3. RMSprop (The Adaptive Brake)
$$s_{t+1} = \gamma s_t + (1 - \gamma) g_t^2, \qquad \theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{s_{t+1}} + \epsilon} g_t$$
* **How the goat behaves**: Automatically measures the volatility of each brain knob. If a tiger ambush causes huge, wild panic gradients, RMSprop steps firmly on the brake ($\div \sqrt{s}$). When the goat enters quiet, flat grazing meadows, RMSprop steps on the gas to explore faster!

---

### 4. Adam (The Master Goat Driver 🥇)
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad (\text{Momentum}), \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad (\text{Adaptive Scale})$$
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$
* **How the goat behaves**: Combines the forward momentum of **The Heavy Runner** with the safety brakes of **RMSprop**. Adam cuts the goat's steering and throttle errors from $0.0645$ all the way down to **$0.0048$** (a **$95\%$ reduction in mistakes**!), turning the goat into a master driver that hugs corners and avoids predators flawlessly.

---

## 3. 🧱 Generic Minimal Code Pattern (Reusable in Any PyTorch Project)

Here is a complete, standalone 30-line PyTorch training loop demonstrating `nn.Module`, `DataLoader`, and `torch.optim.Adam`:

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Define Network Architecture
class GenericMLP(nn.Module):
    def __init__(self, in_dim=8, hidden_dim=8, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        steer = torch.tanh(out[:, 0:1])
        throttle = torch.sigmoid(out[:, 1:2])
        return torch.cat([steer, throttle], dim=1)

# 2. Setup Data, Model, Loss & Optimizer
X_dummy = torch.randn(500, 8)
Y_dummy = torch.randn(500, 2)
loader = DataLoader(TensorDataset(X_dummy, Y_dummy), batch_size=32, shuffle=True)

model = GenericMLP(8, 8, 2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 3. Canonical PyTorch Training Loop
for epoch in range(10):
    for batch_x, batch_y in loader:
        optimizer.zero_grad()               # 1. Clear old gradients
        preds = model(batch_x)              # 2. Forward pass
        loss = criterion(preds, batch_y)    # 3. Compute loss
        loss.backward()                     # 4. Autograd backward pass
        optimizer.step()                    # 5. Update weights (Adam)

print(f"Final Batch Loss: {loss.item():.4f}")
```

---

## 4. 🐐 How Our Project Code Works

| File | Class / Function | Purpose in Our Simulation |
| :--- | :--- | :--- |
| [`pytorch_goat_net.py`](./pytorch_goat_net.py) | `PyTorchGoatNet` | `nn.Module` representing the 90-parameter Goat Brain ($8 \to 8 \to 2$) with bidirectional weight conversion (`load_numpy_weights()` / `get_numpy_weights()`). |
| [`autograd_equivalence_test.py`](./autograd_equivalence_test.py) | `test_autograd_equivalence()` | Mathematical verification proving that PyTorch's `loss.backward()` computes the **exact same gradient numbers** as our Phase 13 scratch code ($1.2 \times 10^{-16}$ relative error). |
| [`train_pytorch.py`](./train_pytorch.py) | `train_pytorch()` | Modern PyTorch training loop on 2,000 expert samples using `GoatExpertDataset`, `DataLoader`, and `torch.optim.Adam`. |
| [`optimizer_benchmark.py`](./optimizer_benchmark.py) | `run_optimizer_comparison()` | Benchmarks Vanilla SGD vs Momentum vs RMSprop vs Adam and renders the 4-panel publication visualizer. |

---

## 5. 🔬 Step-by-Step Reproduction Guide

### Commands:
```bash
cd phase_14_pytorch

# 1. Run Autograd Mathematical Equivalence Test:
python autograd_equivalence_test.py

# 2. Train Brain via PyTorch Adam (300 Epochs):
python train_pytorch.py

# 3. Generate 4-Panel Optimizer Benchmark:
python optimizer_benchmark.py
```

### 🔍 Autograd Equivalence Verification:
```
Seed | Batch Size | Relative Difference | Verification Verdict
-------------------------------------------------------------------
42   | 1          | 8.55e-19            | [PASS] Floating-Point Exact Match
101  | 16         | 9.27e-17            | [PASS] Floating-Point Exact Match
2024 | 64         | 1.16e-16            | [PASS] Floating-Point Exact Match
777  | 250        | 2.11e-16            | [PASS] Floating-Point Exact Match
```

### 🏆 Optimizer Leaderboard (250 Epochs on Validation Set):
```
Optimizer                 | Hyperparameters         | Final Val MSE | Performance vs Vanilla SGD
------------------------------------------------------------------------------------------------
Vanilla SGD               | lr = 0.25               | 0.0645        | Baseline (Oscillates)
SGD + Momentum            | lr = 0.15, beta = 0.90  | 0.0245        | 2.6x Better (Accelerates)
RMSprop                   | lr = 0.003, alpha = 0.99| 0.0211        | 3.1x Better (Adaptive scaling)
Adam                      | lr = 0.01, betas=(0.9,0.999)| 0.0048 🥇 | 13.4x Better (Lowest Loss Champion!)
```

### 📈 Exported Publication Visualizations ([`plots/`](../plots)):
* [`plots/phase_14_pytorch_benchmark.png`](../plots/phase_14_pytorch_benchmark.png):
  * **Panel 1 (Autograd Equivalence)**: All 90 parameters lock on $y = x$ with $1.2 \times 10^{-16}$ relative difference.
  * **Panel 2 (Optimizer Battle)**: Green Adam curve descends smoothly and rapidly past SGD, Momentum, and RMSprop.
  * **Panel 3 (Adam Dynamics)**: Plasma scatter of 1st moment ($|m_t|$) vs 2nd moment ($\sqrt{v_t}$) across all 90 parameters.
  * **Panel 4 (Leaderboard)**: Bar chart illustrating final loss reduction ($0.0645 \to 0.0245 \to 0.0211 \to \mathbf{0.0048}$).

---

## 💡 Why This Isn't Enough (Bridge to Phase 15)

Up until now (Phases 11–14), our neural goat learned exclusively through **Supervised Imitation Learning (Behavioral Cloning)**:
* An expert driving instructor recorded 2,500 state-action pairs.
* The goat tried to memorize and copy what the human/expert did.

**The Fatal Limitation of Imitation Learning**:
1. If the expert makes a mistake, the AI copies the mistake.
2. If the goat gets into a weird situation never seen in the dataset, it has no idea what to do!
3. The AI can *never become smarter than the teacher who recorded the data*.

In **Phase 15: Reinforcement Learning**, we throw away the dataset. The goat is placed back into the live world to learn directly from its own actions, trial-and-error, and rewards—discovering strategies that even human experts never thought of!
