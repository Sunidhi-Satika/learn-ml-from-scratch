"""
Phase 16: Model-Free Q-Learning Training Pipeline

Trains the QLearningAgent on GridGoatMDP across 1,000 episodes using:
- Epsilon Decay Schedule (1.0 -> 0.05)
- Temporal Difference (TD) Bellman Updates
- Saves the trained Q-Table to: `checkpoints/tabular_q_table.npy`
"""

import os
import sys
import time
import numpy as np
from typing import Dict, List, Tuple

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_15_reinforcement_learning")))
from grid_goat_mdp import GridGoatMDP
from q_learning_agent import QLearningAgent


def train_q_learning(
    mdp: GridGoatMDP,
    agent: QLearningAgent,
    num_episodes: int = 1000,
    max_steps_per_episode: int = 100,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    random_tie_break: bool = True,
    seed: int = 42,
) -> Dict[str, list]:
    """
    Trains the Q-Learning agent via environment interaction.
    """
    np.random.seed(seed)

    history = {
        "episode": [],
        "reward": [],
        "steps": [],
        "epsilon": [],
        "mean_td_error": [],
        "grass_collected": [],
        "tiger_deaths": [],
    }

    epsilon = epsilon_start
    start_time = time.perf_counter()

    for ep in range(num_episodes):
        curr_state = mdp.pos_to_state((0, 0))
        episode_reward = 0.0
        td_errors = []
        is_grass = False
        is_tiger = False

        for step in range(max_steps_per_episode):
            # 1. Action selection (Epsilon-Greedy)
            action = agent.select_action(curr_state, epsilon=epsilon, random_tie_break=random_tie_break)

            # 2. Environment transition
            transitions = mdp.get_transitions(curr_state, action)
            probs = [t[0] for t in transitions]
            idx = np.random.choice(len(transitions), p=probs)
            prob, next_state, reward, done = transitions[idx]

            # 3. Temporal Difference (TD) Q-Learning Update
            td_err = agent.update(curr_state, action, reward, next_state, done)
            td_errors.append(td_err)

            curr_state = next_state
            episode_reward += reward

            if done:
                pos = mdp.state_to_pos(next_state)
                if pos == mdp.grass_pos:
                    is_grass = True
                elif pos == mdp.tiger_pos:
                    is_tiger = True
                break

        # Decay epsilon after each episode
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Log telemetry
        history["episode"].append(ep)
        history["reward"].append(episode_reward)
        history["steps"].append(step + 1)
        history["epsilon"].append(epsilon)
        history["mean_td_error"].append(float(np.mean(td_errors)) if td_errors else 0.0)
        history["grass_collected"].append(1 if is_grass else 0)
        history["tiger_deaths"].append(1 if is_tiger else 0)

        if (ep + 1) % 100 == 0 or ep == num_episodes - 1:
            recent_rewards = history["reward"][-50:]
            recent_grass = sum(history["grass_collected"][-50:])
            recent_deaths = sum(history["tiger_deaths"][-50:])
            avg_rew = np.mean(recent_rewards)
            avg_steps = np.mean(history["steps"][-50:])
            print(f"Episode {ep+1:04d}/{num_episodes:04d} | Avg Reward (last 50): {avg_rew:+6.2f} | Avg Steps: {avg_steps:4.1f} | Grass: {recent_grass:2d}/50 | Deaths: {recent_deaths:2d}/50 | eps: {epsilon:.3f}")

    total_time = time.perf_counter() - start_time
    print(f"\nTraining completed in {total_time:.3f} seconds ({num_episodes / total_time:.1f} episodes/sec)!")
    return history


def main():
    print("=" * 80)
    print("PHASE 16: TABULAR Q-LEARNING TRAINING PIPELINE")
    print("=" * 80)

    mdp = GridGoatMDP()
    agent = QLearningAgent(num_states=mdp.num_states, num_actions=mdp.num_actions, learning_rate=0.15, gamma=0.95)

    history = train_q_learning(
        mdp=mdp,
        agent=agent,
        num_episodes=1000,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=42,
    )

    # Performance summary
    early_rewards = np.mean(history["reward"][:50])
    late_rewards = np.mean(history["reward"][-100:])
    final_success_rate = (sum(history["grass_collected"][-100:]) / 100.0) * 100.0

    print("\n" + "=" * 80)
    print("FINAL PERFORMANCE SUMMARY (Tabular Q-Learning):")
    print(f"  Early Exploration Reward (Ep 1-50):   {early_rewards:+6.2f}")
    print(f"  Final Converged Reward (Ep 901-1000): {late_rewards:+6.2f}")
    print(f"  Final Grass Gather Rate:              {final_success_rate:.1f}%")
    print("=" * 80)

    # Save Checkpoint
    checkpoint_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "tabular_q_table.npy")
    agent.save_q_table(checkpoint_path)
    print(f"\n -> Saved Trained Q-Table Checkpoint to:\n    {checkpoint_path}")


if __name__ == "__main__":
    main()
