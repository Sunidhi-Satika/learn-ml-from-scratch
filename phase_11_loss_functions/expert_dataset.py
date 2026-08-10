"""
Phase 11: Expert Demonstration Dataset Generator (Imitation Learning Data)

Rolls out an expert continuous policy inside the Gymnasium environment to record
clean state-action pairs: (Sensory Inputs X -> Optimal Continuous Motor Actions Y).
"""

import os
import sys
import numpy as np
from typing import Tuple

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_10_env_interfaces")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))

from gym_goat_world import GoatWorldEnv


def expert_policy(obs: np.ndarray) -> np.ndarray:
    """
    Continuous Expert Heuristic Policy:
    1. Smooth Proportional Steering toward nearest Grass.
    2. Continuous Repulsive Force away from Tigers within danger radius (0.40).
    3. Adaptive Throttle: High speed when aligned with food or fleeing tigers.
    """
    food_dist = obs[0]
    food_angle = obs[1]   # in [-1, 1]
    tiger_dist = obs[2]
    tiger_angle = obs[3]  # in [-1, 1]

    # 1. Base Foraging: smooth continuous steering toward food
    steer = float(np.clip(food_angle * 1.5, -1.0, 1.0))
    # Full speed when facing food, slower when turning sharply
    alignment = max(0.0, 1.0 - abs(food_angle))
    throttle = float(0.45 + 0.45 * (alignment ** 2))

    # 2. Tiger Repulsion: continuous potential field
    if tiger_dist < 0.40:
        repulsion_strength = (0.40 - tiger_dist) / 0.40  # 0.0 to 1.0
        evasion_steer = -1.0 if tiger_angle > 0 else 1.0
        steer = float(np.clip((1.0 - repulsion_strength) * steer + repulsion_strength * evasion_steer, -1.0, 1.0))
        throttle = float(np.clip(throttle + repulsion_strength * 0.4, 0.0, 1.0))

    return np.array([steer, throttle], dtype=np.float32)


def generate_expert_dataset(num_samples: int = 2500, save_path: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates (X_train, y_train, X_val, y_val) and saves to .npz file."""
    env = GoatWorldEnv(max_episode_steps=500)
    
    observations = []
    actions = []
    
    seed = 42
    obs, info = env.reset(seed=seed)
    
    while len(observations) < num_samples:
        act = expert_policy(obs)
        observations.append(obs.copy())
        actions.append(act.copy())
        
        obs, reward, terminated, truncated, info = env.step(act)
        
        if terminated or truncated:
            seed += 1
            obs, info = env.reset(seed=seed)

    X = np.array(observations[:num_samples], dtype=np.float32)
    Y = np.array(actions[:num_samples], dtype=np.float32)

    # 80/20 Train/Validation Split
    split_idx = int(num_samples * 0.8)
    X_train, y_train = X[:split_idx], Y[:split_idx]
    X_val, y_val = X[split_idx:], Y[split_idx:]

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez_compressed(save_path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
        print(f" -> Saved Clean Continuous Expert Dataset to: {save_path}")
        print(f"    Train Samples: {len(X_train)} | Validation Samples: {len(X_val)}")
        print(f"    X shape: {X_train.shape} | Y shape: {y_train.shape}")
        print(f"    Y Steer Mean: {np.mean(y_train[:,0]):+.3f} (Std: {np.std(y_train[:,0]):.3f})")
        print(f"    Y Throttle Mean: {np.mean(y_train[:,1]):.3f} (Std: {np.std(y_train[:,1]):.3f})")

    return X_train, y_train, X_val, y_val


def load_expert_dataset(filepath: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), "expert_goat_dataset.npz")
        
    if not os.path.exists(filepath):
        print("Dataset not found on disk, generating new clean expert dataset...")
        return generate_expert_dataset(num_samples=2500, save_path=filepath)
        
    data = np.load(filepath)
    return data["X_train"], data["y_train"], data["X_val"], data["y_val"]


if __name__ == "__main__":
    out_file = os.path.join(os.path.dirname(__file__), "expert_goat_dataset.npz")
    generate_expert_dataset(num_samples=2500, save_path=out_file)
