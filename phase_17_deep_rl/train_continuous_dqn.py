"""
Phase 17: Continuous Savanna Deep Q-Network (DQN) Training Pipeline

Trains a 5-action Deep Q-Network directly inside the continuous Gymnasium GoatWorldEnv:
- 8 Continuous Sensory Inputs: (Grass Dist/Angle, Tiger Dist/Angle, Energy, Wall X/Y, Speed)
- 5 Discrete Motor Actions: (Turn Left, Turn Right, Straight, Sprint, Brake)
- Experience Replay Memory + Frozen Target Network
- Saves trained continuous brain to: `checkpoints/continuous_dqn_brain.pth`
"""

import os
import sys
import time
import numpy as np
import torch
from typing import Dict

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_10_env_interfaces")))
from gym_goat_world import GoatWorldEnv
from dqn_agent import DQNAgent


def train_continuous_dqn(
    num_episodes: int = 250,
    max_steps_per_episode: int = 400,
    target_sync_freq: int = 200,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.985,
    seed: int = 42,
) -> DQNAgent:
    """
    Trains a Deep Q-Network inside the continuous 2D physics ecosystem.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = GoatWorldEnv(width=850, height=700, num_food=50, num_predators=2, predator_speed=2.2, max_episode_steps=max_steps_per_episode)
    agent = DQNAgent(
        state_dim=8,
        num_actions=5,
        hidden_dim=64,
        learning_rate=5e-4,
        gamma=0.99,
        buffer_capacity=30000,
        batch_size=64,
        use_target_net=True,
    )

    epsilon = epsilon_start
    total_steps = 0
    start_time = time.perf_counter()

    print("=" * 80)
    print("TRAINING DEEP Q-NETWORK ON CONTINUOUS LIVING SAVANNA (GoatWorldEnv)")
    print(f"  Senses: 8 continuous inputs | Actions: 5 motor actions | Replay Capacity: 20,000")
    print("=" * 80)

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        episode_reward = 0.0
        grass_eaten = 0
        steps = 0

        for step in range(max_steps_per_episode):
            total_steps += 1
            steps += 1

            # 1. Action selection (Epsilon-Greedy via Neural Network)
            action = agent.select_action(obs, epsilon=epsilon)

            # 2. Environment step (Discrete action map)
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated

            # 3. Store experience in Replay Buffer
            agent.store_transition(obs, action, reward, next_obs, done)

            # 4. Neural gradient update
            agent.train_step()

            # 5. Periodic Target Network Sync
            if total_steps % target_sync_freq == 0:
                agent.sync_target_net()

            obs = next_obs
            episode_reward += reward

            if step_info.get("food_eaten", 0) > grass_eaten:
                grass_eaten = step_info["food_eaten"]

            if done:
                break

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (ep + 1) % 25 == 0 or ep == num_episodes - 1:
            print(f"Episode {ep+1:03d}/{num_episodes:03d} | Reward: {episode_reward:+6.1f} | Steps: {steps:3d} | Grass: {grass_eaten:2d} | Survived: {not terminated} | eps: {epsilon:.3f}")

    total_time = time.perf_counter() - start_time
    print(f"\nContinuous DQN Training completed in {total_time:.2f} seconds ({num_episodes/total_time:.1f} eps/sec)!")

    # Save Checkpoint
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "continuous_dqn_brain.pth")
    agent.save_checkpoint(checkpoint_path)
    print(f" -> Saved Continuous DQN Brain Checkpoint to:\n    {checkpoint_path}\n")

    return agent


if __name__ == "__main__":
    train_continuous_dqn(num_episodes=200)
