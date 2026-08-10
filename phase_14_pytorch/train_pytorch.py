"""
Phase 14: Modern PyTorch Training Pipeline

Trains the PyTorchGoatNet on the 2,000-sample Expert Imitation Dataset using:
- PyTorch `torch.utils.data.Dataset` & `DataLoader`
- PyTorch `nn.MSELoss()` criterion
- Modern `torch.optim.Adam` optimizer
- Saves checkpoints to both `.pth` (PyTorch state_dict) and `.npy` (1D NumPy vector)
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_11_loss_functions")))
from expert_dataset import load_expert_dataset
from pytorch_goat_net import PyTorchGoatNet


class GoatExpertDataset(Dataset):
    """PyTorch Dataset wrapping the Expert Goat Imitation data."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]


def evaluate_model(model: PyTorchGoatNet, X_val_t: torch.Tensor, y_val_t: torch.Tensor) -> Dict[str, float]:
    """Evaluates validation MSE, MAE, Steering MSE, and Throttle MSE."""
    model.eval()
    with torch.no_grad():
        preds = model(X_val_t)
        diff = preds - y_val_t
        total_mse = float(torch.mean(diff ** 2).item())
        total_mae = float(torch.mean(torch.abs(diff)).item())
        steer_mse = float(torch.mean((preds[:, 0] - y_val_t[:, 0]) ** 2).item())
        throttle_mse = float(torch.mean((preds[:, 1] - y_val_t[:, 1]) ** 2).item())
    return {
        "val_mse": total_mse,
        "val_mae": total_mae,
        "val_steer_mse": steer_mse,
        "val_throttle_mse": throttle_mse,
    }


def train_pytorch(
    model: PyTorchGoatNet,
    train_loader: DataLoader,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    learning_rate: float = 0.01,
    epochs: int = 300,
) -> Dict[str, list]:
    """
    Standard modern PyTorch training loop with Adam optimizer.
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "epoch": [],
        "train_mse": [],
        "val_mse": [],
        "val_mae": [],
        "val_steer_mse": [],
        "val_throttle_mse": [],
    }

    start_time = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            # 1. Zero gradients
            optimizer.zero_grad()

            # 2. Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            # 3. Backward pass (Autograd)
            loss.backward()

            # 4. Optimizer step (Adam parameter update)
            optimizer.step()

        # Telemetry logging every 10 epochs
        if epoch % 10 == 0 or epoch == epochs - 1:
            eval_metrics = evaluate_model(model, X_val_t, y_val_t)
            with torch.no_grad():
                train_loss = float(criterion(model(X_train_t), y_train_t).item())

            history["epoch"].append(epoch)
            history["train_mse"].append(train_loss)
            history["val_mse"].append(eval_metrics["val_mse"])
            history["val_mae"].append(eval_metrics["val_mae"])
            history["val_steer_mse"].append(eval_metrics["val_steer_mse"])
            history["val_throttle_mse"].append(eval_metrics["val_throttle_mse"])

            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:03d}/{epochs:03d} | Train MSE: {train_loss:.4f} | Val MSE: {eval_metrics['val_mse']:.4f} | Steer MSE: {eval_metrics['val_steer_mse']:.4f} | Throttle MSE: {eval_metrics['val_throttle_mse']:.4f}")

    total_time = time.perf_counter() - start_time
    print(f"\nTraining completed in {total_time:.3f} seconds ({epochs / total_time:.1f} epochs/sec)!")
    return history


def main():
    print("=" * 80)
    print("PHASE 14: PYTORCH TRAINING PIPELINE (nn.Module, DataLoader, Adam Optimizer)")
    print("=" * 80)

    # 1. Load Dataset
    X_train, y_train, X_val, y_val = load_expert_dataset()
    print(f"Loaded Expert Dataset: {len(X_train)} Train | {len(X_val)} Validation Samples\n")

    train_dataset = GoatExpertDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=250, shuffle=True)

    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).float()
    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).float()

    # 2. Initialize Model with fixed seed for high-loss starting point
    torch.manual_seed(1)
    np.random.seed(1)
    model = PyTorchGoatNet(input_dim=8, hidden_dim=8, output_dim=2)

    init_metrics = evaluate_model(model, X_val_t, y_val_t)
    initial_loss = init_metrics["val_mse"]
    print(f"Initial Untrained Brain Validation MSE: {initial_loss:.4f}\n")

    # 3. Train via PyTorch Adam
    history = train_pytorch(
        model=model,
        train_loader=train_loader,
        X_train_t=X_train_t,
        y_train_t=y_train_t,
        X_val_t=X_val_t,
        y_val_t=y_val_t,
        learning_rate=0.01,
        epochs=300,
    )

    final_loss = history["val_mse"][-1]
    final_steer = history["val_steer_mse"][-1]
    final_throttle = history["val_throttle_mse"][-1]
    reduction = ((initial_loss - final_loss) / initial_loss) * 100.0

    print("\n" + "=" * 80)
    print("FINAL PERFORMANCE SUMMARY (PyTorch + Adam):")
    print(f"  Initial Val MSE:      {initial_loss:.4f}")
    print(f"  Final Val MSE:        {final_loss:.4f} ({reduction:.1f}% Loss Reduction!)")
    print(f"  Final Steer MSE:      {final_steer:.4f}")
    print(f"  Final Throttle MSE:   {final_throttle:.4f}")
    print("=" * 80)

    # 4. Save Checkpoints
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)

    pth_path = os.path.join(checkpoint_dir, "pytorch_trained_brain.pth")
    npy_path = os.path.join(checkpoint_dir, "pytorch_trained_brain.npy")

    torch.save(model.state_dict(), pth_path)
    np.save(npy_path, model.get_numpy_weights())

    print(f"\n -> Saved PyTorch state_dict checkpoint to: {pth_path}")
    print(f" -> Saved NumPy 1D vector checkpoint to:   {npy_path}")


if __name__ == "__main__":
    main()
