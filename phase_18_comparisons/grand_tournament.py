"""
Phase 18: The Grand ML Tournament (Quality of Life & Ecological Mastery Benchmark)

Evaluates all major AI Paradigms across 50 Standardized Random Seeds:
1. 🎲 Random Walker Baseline (Phase 01)
2. 🧬 Evolved Scalar Genome Policy (Phase 05)
3. 🧠 Neuroevolution GA Neural Brain (Phase 08)
4. 🎓 Supervised PyTorch Backprop Brain (Phase 14)
5. 🚀 Continuous Deep Q-Network (DQN) Brain (Phase 17)

Evaluation Criteria:
- 🌟 Quality of Life (QoL) Index: Holistic metric = Grass*20 + Lifespan%*100 + Territory%*50 + Dodges*5
- 🌿 Foraging Productivity: Total grass clumps harvested
- ⏳ Lifespan Fraction (% of life lived): Steps / 500
- 🗺️ Territory Explored: % of 100 map sectors visited (penalizes corner-camping cowards!)
- 🐅 Tiger Dodges: Active evasions performed in close encounters
- ⚡ Inference Latency: Microseconds per decision step
"""

import os
import sys
import time
import math
import numpy as np
import torch
from typing import Dict, List, Tuple

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_10_env_interfaces")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_14_pytorch")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_17_deep_rl")))

from gym_goat_world import GoatWorldEnv
from neural_net import NeuralNet
from pytorch_goat_net import PyTorchGoatNet
from dqn_agent import DQNAgent


class TournamentAgent:
    """Base wrapper for tournament evaluation."""
    def __init__(self, name: str, color: str, paradigm: str):
        self.name = name
        self.color = color
        self.paradigm = paradigm

    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomAgent(TournamentAgent):
    def __init__(self):
        super().__init__("Random Walker", "#a0aec0", "Baseline")

    def act(self, obs: np.ndarray) -> np.ndarray:
        steer = float(np.random.uniform(-1.0, 1.0))
        throttle = float(np.random.uniform(0.0, 1.0))
        return np.array([steer, throttle], dtype=np.float32)


class GenomeHeuristicAgent(TournamentAgent):
    """Phase 05 Evolved Phenotypic Trait Sliders."""
    def __init__(self):
        super().__init__("Evolved Genome", "#e67e22", "Genetic Algorithm")
        self.speed_gene = 0.85
        self.turn_rate_gene = 0.90
        self.flee_dist_gene = 0.35

    def act(self, obs: np.ndarray) -> np.ndarray:
        food_angle = obs[1]
        tiger_dist = obs[2]
        tiger_angle = obs[3]

        if tiger_dist < self.flee_dist_gene:
            steer = -1.0 * np.sign(tiger_angle) if abs(tiger_angle) > 0.05 else 1.0
            throttle = 1.0
        else:
            steer = float(np.clip(food_angle * self.turn_rate_gene * 1.5, -1.0, 1.0))
            throttle = float(np.clip(self.speed_gene * (1.0 - abs(food_angle) * 0.5), 0.2, 1.0))

        return np.array([steer, throttle], dtype=np.float32)


class NeuroevolutionAgent(TournamentAgent):
    """Phase 08 Evolved 90-Synapse Neural Brain."""
    def __init__(self):
        super().__init__("Neuroevolution (GA)", "#9b59b6", "Evolutionary NN")
        self.net = NeuralNet(8, 8, 2)
        ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
        if os.path.exists(ckpt):
            self.net.set_weights_flat(np.load(ckpt))

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.net.forward(obs)


class SupervisedPyTorchAgent(TournamentAgent):
    """Phase 14 Supervised PyTorch Brain (Adam Backprop)."""
    def __init__(self):
        super().__init__("Supervised PyTorch", "#3498db", "Supervised Learning")
        self.net = PyTorchGoatNet(8, 8, 2)
        ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "pytorch_trained_brain.pth"))
        if os.path.exists(ckpt):
            self.net.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.net.eval()

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            s_t = torch.from_numpy(obs).float().unsqueeze(0)
            return self.net(s_t).numpy()[0]


class DeepQNetworkAgent(TournamentAgent):
    """Phase 17 Continuous Deep Q-Network (DQN)."""
    def __init__(self):
        super().__init__("Deep Q-Network (DQN)", "#2ecc71", "Deep Reinforcement Learning")
        self.agent = DQNAgent(state_dim=8, num_actions=5, hidden_dim=64)
        ckpt = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "continuous_dqn_brain.pth"))
        if os.path.exists(ckpt):
            self.agent.load_checkpoint(ckpt)

    def act(self, obs: np.ndarray) -> np.ndarray:
        a_idx = self.agent.select_action(obs, epsilon=0.0)
        return GoatWorldEnv.DISCRETE_ACTION_MAP[a_idx]


def evaluate_tournament(num_seeds: int = 50, episode_max_steps: int = 500) -> Dict[str, dict]:
    """Runs a 50-seed standardized tournament across all paradigms."""
    env = GoatWorldEnv(width=850, height=700, num_food=50, num_predators=2, predator_speed=2.2, max_episode_steps=episode_max_steps)

    agents: List[TournamentAgent] = [
        RandomAgent(),
        GenomeHeuristicAgent(),
        NeuroevolutionAgent(),
        SupervisedPyTorchAgent(),
        DeepQNetworkAgent(),
    ]

    results = {}

    print("=" * 115)
    print(f"THE GRAND ML TOURNAMENT: EVALUATING {len(agents)} PARADIGMS ON QUALITY OF LIFE ACROSS {num_seeds} RANDOM SEEDS")
    print("=" * 115)

    for agent in agents:
        qol_scores = []
        grass_eaten_list = []
        lifespan_pcts = []
        territory_covs = []
        dodges_list = []
        latencies_us = []
        rewards = []

        for seed in range(100, 100 + num_seeds):
            obs, info = env.reset(seed=seed)
            ep_reward = 0.0
            last_info = info

            for step in range(episode_max_steps):
                t0 = time.perf_counter()
                action = agent.act(obs)
                t_lat = (time.perf_counter() - t0) * 1e6
                latencies_us.append(t_lat)

                obs, reward, terminated, truncated, step_info = env.step(action)
                ep_reward += reward
                last_info = step_info

                if terminated or truncated:
                    break

            rewards.append(ep_reward)
            qol_scores.append(last_info.get("qol_score", 0.0))
            grass_eaten_list.append(last_info.get("food_eaten", 0))
            lifespan_pcts.append(last_info.get("lifespan_fraction", 0.0) * 100.0)
            territory_covs.append(last_info.get("territory_coverage", 0.0) * 100.0)
            dodges_list.append(last_info.get("tiger_dodges", 0))

        mean_qol = float(np.mean(qol_scores))
        std_qol = float(np.std(qol_scores))
        mean_grass = float(np.mean(grass_eaten_list))
        mean_life_pct = float(np.mean(lifespan_pcts))
        mean_territory = float(np.mean(territory_covs))
        mean_dodges = float(np.mean(dodges_list))
        avg_lat = float(np.mean(latencies_us))
        mean_rew = float(np.mean(rewards))

        results[agent.name] = {
            "paradigm": agent.paradigm,
            "color": agent.color,
            "mean_qol": mean_qol,
            "std_qol": std_qol,
            "mean_grass": mean_grass,
            "mean_lifespan_pct": mean_life_pct,
            "mean_territory": mean_territory,
            "mean_dodges": mean_dodges,
            "latency_us": avg_lat,
            "mean_reward": mean_rew,
            "raw_qol": qol_scores,
            "raw_grass": grass_eaten_list,
            "raw_lifespan_pct": lifespan_pcts,
            "raw_territory": territory_covs,
            "raw_dodges": dodges_list,
        }

        print(f" {agent.name:25s} | QoL Score: {mean_qol:6.1f}±{std_qol:4.1f} | Grass: {mean_grass:4.1f} | Lifespan: {mean_life_pct:5.1f}% | Territory: {mean_territory:4.1f}% | Dodges: {mean_dodges:4.1f}")

    return results


def print_leaderboard(results: dict):
    """Prints a beautiful markdown leaderboard table ranked by Quality of Life."""
    print("\n" + "=" * 115)
    print("🏆 THE GRAND FINALE LEADERBOARD (Ranked by Ecological Quality of Life Index):")
    print("=" * 115)
    
    sorted_agents = sorted(results.keys(), key=lambda k: results[k]["mean_qol"], reverse=True)

    header = f"Rank | {'Algorithm Paradigm':26s} | {'QoL Score (μ±σ)':18s} | {'Grass Eaten':12s} | {'Lifespan %':11s} | {'Territory':10s} | {'Inference':9s}"
    print(header)
    print("-" * 115)

    medals = ["🥇 1st", "🥈 2nd", "🥉 3rd", "  4th", "  5th"]
    for idx, name in enumerate(sorted_agents):
        d = results[name]
        rank_str = medals[idx] if idx < len(medals) else f"  {idx+1}th"
        qol_str = f"{d['mean_qol']:6.1f} ± {d['std_qol']:4.1f}"
        print(f"{rank_str} | {name:26s} | {qol_str:18s} | {d['mean_grass']:4.1f} clumps  | {d['mean_lifespan_pct']:5.1f}%      | {d['mean_territory']:4.1f}%     | {d['latency_us']:5.1f} µs")

    print("=" * 115)


def main():
    results = evaluate_tournament(num_seeds=50, episode_max_steps=500)
    print_leaderboard(results)

    # Save Results for Plotting
    save_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "grand_tournament_results.npy"))
    np.save(save_path, results)
    print(f"\n -> Saved Tournament Results to:\n    {save_path}")


if __name__ == "__main__":
    main()
