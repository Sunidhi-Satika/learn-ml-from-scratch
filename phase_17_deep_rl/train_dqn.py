"""
Phase 17: Deep Q-Network (DQN) Training Pipeline

Trains the PyTorch Neural Goat Brain on GridGoatMDP across 400 episodes using:
- Experience Replay Memory
- Periodic Frozen Target Network Syncing
- Huber TD Loss & Adam Optimizer
- Saves trained model to: `checkpoints/dqn_trained_brain.pth`
"""

import os
import sys
import time
import numpy as np
import torch
from typing import Dict, List

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_15_reinforcement_learning")))
from grid_goat_mdp import GridGoatMDP
from dqn_brain import state_to_features
from dqn_agent import DQNAgent


def train_dqn(
    mdp: GridGoatMDP,
    agent: DQNAgent,
    num_episodes: int = 400,
    max_steps_per_episode: int = 100,
    target_sync_freq: int = 150,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.99,
    seed: int = 42,
) -> Dict[str, list]:
    """
    Trains the DQN agent via continuous environment interaction.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    history = {
        "episode": [],
        "reward": [],
        "steps": [],
        "loss": [],
        "epsilon": [],
        "grass_collected": [],
        "tiger_deaths": [],
    }

    epsilon = epsilon_start
    total_steps = 0
    start_time = time.perf_counter()

    for ep in range(num_episodes):
        curr_pos = (0, 0)
        curr_state = mdp.pos_to_state(curr_pos)
        curr_feat = state_to_features(curr_pos, mdp)

        episode_reward = 0.0
        episode_losses = []
        is_grass = False
        is_tiger = False

        for step in range(max_steps_per_episode):
            total_steps += 1

            # 1. Action selection (Epsilon-Greedy via Neural Network)
            action = agent.select_action(curr_feat, epsilon=epsilon)

            # 2. Environment transition
            transitions = mdp.get_transitions(curr_state, action)
            probs = [t[0] for t in transitions]
            idx = np.random.choice(len(transitions), p=probs)
            prob, next_state, reward, done = transitions[idx]
            next_pos = mdp.state_to_pos(next_state)
            next_feat = state_to_features(next_pos, mdp)

            # 3. Store experience in Replay Buffer
            agent.store_transition(curr_feat, action, reward, next_feat, done)

            # 4. Neural Network Gradient Descent Step
            loss_val = agent.train_step()
            if loss_val is not None:
                episode_losses.append(loss_val)

            # 5. Periodic Target Network Syncing
            if total_steps % target_sync_freq == 0 and agent.use_target_net:
                agent.sync_target_net()

            curr_state = next_state
            curr_feat = next_feat
            episode_reward += reward

            if done:
                if next_pos == mdp.grass_pos:
                    is_grass = True
                elif next_pos == mdp.tiger_pos:
                    is_tiger = True
                break

        # Decay epsilon after each episode
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Log telemetry
        history["episode"].append(ep)
        history["reward"].append(episode_reward)
        history["steps"].append(step + 1)
        history["loss"].append(float(np.mean(episode_losses)) if episode_losses else 0.0)
        history["epsilon"].append(epsilon)
        history["grass_collected"].append(1 if is_grass else 0)
        history["tiger_deaths"].append(1 if is_tiger else 0)

        if (ep + 1) % 50 == 0 or ep == num_episodes - 1:
            recent_rew = np.mean(history["reward"][-50:])
            recent_steps = np.mean(history["steps"][-50:])
            recent_grass = sum(history["grass_collected"][-50:])
            recent_deaths = sum(history["tiger_deaths"][-50:])
            avg_loss = np.mean(history["loss"][-50:])
            print(f"Episode {ep+1:03d}/{num_episodes:03d} | Avg Reward: {recent_rew:+6.2f} | Avg Steps: {recent_steps:4.1f} | Grass: {recent_grass:2d}/50 | Deaths: {recent_deaths:2d}/50 | Loss: {avg_loss:6.4f} | eps: {epsilon:.3f}")

    total_time = time.perf_counter() - start_time
    print(f"\nDQN Training completed in {total_time:.3f} seconds ({num_episodes / total_time:.1f} episodes/sec)!")
    return history


def main():
    print("=" * 80)
    print("PHASE 17: DEEP Q-NETWORK (DQN) TRAINING PIPELINE")
    print("=" * 80)

    mdp = GridGoatMDP()
    agent = DQNAgent(state_dim=6, num_actions=4, hidden_dim=64, learning_rate=1e-3, gamma=0.95)

    history = train_dqn(
        mdp=mdp,
        agent=agent,
        num_episodes=400,
        target_sync_freq=150,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.99,
        seed=42,
    )

    # Performance summary
    early_rewards = np.mean(history["reward"][:30])
    late_rewards = np.mean(history["reward"][-50:])
    final_success_rate = (sum(history["grass_collected"][-50:]) / 50.0) * 100.0

    print("\n" + "=" * 80)
    print("FINAL PERFORMANCE SUMMARY (Nature DQN):")
    print(f"  Early Exploration Reward (Ep 1-30):   {early_rewards:+6.2f}")
    print(f"  Final Converged Reward (Ep 351-400):  {late_rewards:+6.2f}")
    print(f"  Final Grass Gather Rate:              {final_success_rate:.1f}%")
    print("=" * 80)

    # Save Checkpoint
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "dqn_trained_brain.pth")
    agent.save_checkpoint(checkpoint_path)
    print(f"\n -> Saved Trained DQN Brain Checkpoint to:\n    {checkpoint_path}")


if __name__ == "__main__":
    main()
