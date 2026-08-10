"""
Phase 14: Mathematical Equivalence Test (PyTorch Autograd vs Phase 13 Scratch Backprop)

Proves that PyTorch's `loss.backward()` calculates the exact same analytical gradients
as our from-scratch NumPy Backpropagation engine from Phase 13!

Pass criteria: Relative Error < 1e-7 across multiple random seeds and batch sizes.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_13_backpropagation")))
from autograd_engine import BackpropNeuralNet
from pytorch_goat_net import PyTorchGoatNet


def extract_pytorch_gradients_flat(model: PyTorchGoatNet) -> np.ndarray:
    """Extracts all 90 parameter gradients from PyTorch model into a 1D NumPy array."""
    g_w1 = model.fc1.weight.grad.detach().cpu().numpy().flatten()
    g_b1 = model.fc1.bias.grad.detach().cpu().numpy().flatten()
    g_w2 = model.fc2.weight.grad.detach().cpu().numpy().flatten()
    g_b2 = model.fc2.bias.grad.detach().cpu().numpy().flatten()
    return np.concatenate([g_w1, g_b1, g_w2, g_b2]).astype(np.float64)


def test_autograd_equivalence(batch_size: int = 16, seed: int = 42, verbose: bool = True) -> float:
    """
    Tests mathematical equivalence of PyTorch autograd vs NumPy scratch backprop.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Initialize random 90-weight parameter vector in float64 for exact precision
    initial_weights = np.random.randn(90) * 0.5

    # 2. Setup Phase 13 Scratch Engine
    scratch_net = BackpropNeuralNet(input_dim=8, hidden_dim=8, output_dim=2)
    scratch_net.set_weights_flat(initial_weights)

    # 3. Setup Phase 14 PyTorch Model (in float64 / double for exact comparison)
    pytorch_net = PyTorchGoatNet(input_dim=8, hidden_dim=8, output_dim=2).double()
    pytorch_net.load_numpy_weights(initial_weights)

    # 4. Generate identical inputs and targets
    X_np = np.random.uniform(-1.0, 1.0, size=(batch_size, 8))
    Y_np = np.zeros((batch_size, 2))
    Y_np[:, 0] = np.random.uniform(-1.0, 1.0, size=batch_size)  # Steer
    Y_np[:, 1] = np.random.uniform(0.0, 1.0, size=batch_size)   # Throttle

    X_torch = torch.from_numpy(X_np).double()
    Y_torch = torch.from_numpy(Y_np).double()

    # 5. Execute Scratch Forward & Backward Pass
    scratch_preds = scratch_net.forward(X_np)
    scratch_grads = scratch_net.get_gradients_flat(Y_np)

    # 6. Execute PyTorch Forward & Backward Pass
    pytorch_net.zero_grad()
    pytorch_preds = pytorch_net(X_torch)
    criterion = nn.MSELoss()  # nn.MSELoss computes mean((y_pred - y_true)**2)
    loss = criterion(pytorch_preds, Y_torch)
    loss.backward()
    pytorch_grads = extract_pytorch_gradients_flat(pytorch_net)

    # 7. Compute Relative Difference
    numerator = np.linalg.norm(pytorch_grads - scratch_grads)
    denominator = np.linalg.norm(pytorch_grads) + np.linalg.norm(scratch_grads)
    rel_error = numerator / (denominator + 1e-15)
    max_abs_diff = np.max(np.abs(pytorch_grads - scratch_grads))

    if verbose:
        print(f"Seed {seed:02d} | Batch Size {batch_size:02d}:")
        print(f"  PyTorch Loss  = {loss.item():.6f} | Scratch Loss = {np.mean((scratch_preds - Y_np)**2):.6f}")
        print(f"  ||grad_torch||   = {np.linalg.norm(pytorch_grads):.6f}")
        print(f"  ||grad_scratch|| = {np.linalg.norm(scratch_grads):.6f}")
        print(f"  Max Absolute Diff= {max_abs_diff:.2e}")
        print(f"  Relative Error   = {rel_error:.2e}  -> {'[PASS] Exact Match!' if rel_error < 1e-7 else '[FAIL]'}")

    return float(rel_error)


def main():
    print("=" * 80)
    print("PHASE 14: AUTOGRAD EQUIVALENCE TEST (PyTorch vs Scratch NumPy Backprop)")
    print("=" * 80)

    test_configs = [
        {"batch_size": 1, "seed": 42},
        {"batch_size": 16, "seed": 101},
        {"batch_size": 64, "seed": 2024},
        {"batch_size": 250, "seed": 777},
    ]

    all_passed = True
    for cfg in test_configs:
        err = test_autograd_equivalence(batch_size=cfg["batch_size"], seed=cfg["seed"], verbose=True)
        if err >= 1e-7:
            all_passed = False

    print("\n" + "=" * 80)
    if all_passed:
        print("RESULT: ALL 4 AUTOGRAD EQUIVALENCE TESTS PASSED (RelError < 1e-7)!")
        print("PyTorch autograd produces the exact same mathematical gradients as our scratch code.")
    else:
        print("RESULT: Equivalence test failed! Please check tensor conversions.")
    print("=" * 80)


if __name__ == "__main__":
    main()
