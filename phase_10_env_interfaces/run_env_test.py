"""
Phase 10: Gymnasium API Conformance Test & Policy Rollout Suite

Validates standard Gymnasium contracts:
1. Observation & Action Space conformance.
2. reset() seed repeatability.
3. step() 5-tuple structure: (obs, reward, terminated, truncated, info).
4. Policy comparison: Random Policy vs Discrete Policy vs Evolved Neural Policy.
"""

import os
import sys
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from gym_goat_world import GoatWorldEnv

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
from neural_net import NeuralNet


def test_api_conformance():
    print("=" * 80)
    print("1. RUNNING GYMNASIUM API CONFORMANCE CHECKS")
    print("=" * 80)

    env = GoatWorldEnv()

    # 1. Observation Space Test
    obs, info = env.reset(seed=42)
    assert isinstance(obs, np.ndarray), "obs must be a numpy array"
    assert obs.shape == (8,), f"obs shape must be (8,), got {obs.shape}"
    assert env.observation_space.contains(obs), "obs values must be within observation_space bounds"
    assert isinstance(info, dict), "info must be a dict"
    print(" [PASS] env.reset(seed=42) returned valid observation and info dict.")

    # 2. Reset Determinism Test
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=123)
    assert np.allclose(obs1, obs2), "reset(seed=123) must be deterministic!"
    print(" [PASS] env.reset() seed determinism verified.")

    # 3. Step Contract Test (Continuous 2D Action)
    action = env.action_space.sample()
    step_res = env.step(action)
    assert len(step_res) == 5, f"step() must return 5 values, got {len(step_res)}"
    next_obs, reward, terminated, truncated, info = step_res

    assert isinstance(next_obs, np.ndarray) and next_obs.shape == (8,)
    assert isinstance(reward, (float, int))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    print(" [PASS] env.step(action) returned valid 5-tuple: (obs, reward, terminated, truncated, info).")

    # 4. Discrete Action Translation Test
    for d_act in range(5):
        d_obs, d_rew, d_term, d_trunc, d_info = env.step(d_act)
        assert isinstance(d_obs, np.ndarray)
    print(" [PASS] Discrete(5) actions translated successfully into continuous control.")
    print("\nAll Gymnasium API conformance checks passed 100%!")


def run_policy_rollouts(num_episodes: int = 5):
    print("\n" + "=" * 80)
    print(f"2. RUNNING POLICY BENCHMARK ROLLOUTS ({num_episodes} Episodes Each)")
    print("=" * 80)

    env = GoatWorldEnv(max_episode_steps=500)

    # Load Evolved Champion Brain
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
    evolved_brain = NeuralNet(8, 8, 2)
    has_checkpoint = False
    if os.path.exists(checkpoint_path):
        evolved_brain.set_weights_flat(np.load(checkpoint_path))
        has_checkpoint = True

    policies = {
        "Random Continuous Policy": lambda s: env.action_space.sample(),
        "Random Discrete Policy": lambda s: env.discrete_action_space.sample(),
    }
    if has_checkpoint:
        policies["Evolved Champion Neural Policy"] = lambda s: evolved_brain.forward(s)

    results = {}
    for pol_name, pol_fn in policies.items():
        ep_rewards = []
        ep_lengths = []
        ep_foods = []
        survivals = []

        for ep in range(num_episodes):
            obs, info = env.reset(seed=1000 + ep * 37)
            total_reward = 0.0
            steps = 0

            while True:
                action = pol_fn(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1

                if terminated or truncated:
                    break

            ep_rewards.append(total_reward)
            ep_lengths.append(steps)
            ep_foods.append(info["food_eaten"])
            survivals.append(1.0 if not info["died_by_tiger"] and steps >= 500 else 0.0)

        results[pol_name] = {
            "reward_mean": float(np.mean(ep_rewards)),
            "reward_std": float(np.std(ep_rewards)),
            "length_mean": float(np.mean(ep_lengths)),
            "food_mean": float(np.mean(ep_foods)),
            "survival_rate": float(np.mean(survivals)) * 100.0,
        }

    # Print Leaderboard
    print(f"{'Policy Name':<34} | {'Mean Reward (μ±σ)':<20} | {'Episode Steps':<14} | {'Grass Eaten':<12} | {'Survival'}")
    print("-" * 95)
    for pol_name, stat in results.items():
        print(f"{pol_name:<34} | {stat['reward_mean']:6.1f} ± {stat['reward_std']:4.1f}        | {stat['length_mean']:5.1f} steps    | {stat['food_mean']:4.1f} grass    | {stat['survival_rate']:.0f}%")
    print("=" * 95)


def main():
    test_api_conformance()
    run_policy_rollouts(num_episodes=5)


if __name__ == "__main__":
    main()
