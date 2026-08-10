"""
Phase 09: Generalization & Overfitting Benchmark Suite

Evaluates our evolved neural brain across 4 diverse unseen worlds (Training Meadow,
Tiger Den, Barren Desert, Labyrinth) and measures the Generalization Gap.
"""

import os
import sys
import argparse
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_08_neuroevolution")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))

from neural_net import NeuralNet
from neural_creature import NeuralCreature
from inspect_brain import create_hand_tuned_brain
from world_environments import get_world_environments, EnvironmentConfig
from fitness_functions import FitnessComposite


def simulate_single_trial(brain: NeuralNet, env: EnvironmentConfig, seed: int, max_steps: int = 500) -> dict:
    np.random.seed(seed)

    start_pos = np.array([env.arena_width / 2.0, env.arena_height / 2.0])
    creature = NeuralCreature(position=start_pos, brain=brain, name="TestGoat")

    food_positions = np.random.uniform(
        [40, 50], [env.arena_width - 40, env.arena_height - 40], size=(env.num_food, 2)
    )

    # Instantiate predators
    predators = []
    for _ in range(env.num_predators):
        p_pos = np.random.uniform([50, 50], [env.arena_width - 50, env.arena_height - 50])
        predators.append({
            "pos": p_pos,
            "heading": np.random.uniform(-np.pi, np.pi),
            "speed": env.predator_speed,
            "vision": env.predator_vision,
        })

    died_pred = False
    alignment_bonus = 0.0

    for step in range(max_steps):
        if not creature.is_alive:
            break

        p_positions = np.array([p["pos"] for p in predators])
        obs = creature.sense(food_positions, p_positions, env.arena_width, env.arena_height)
        creature.act(env.arena_width, env.arena_height)

        # Handle obstacles in labyrinth
        for (ox1, oy1, ox2, oy2) in env.obstacles:
            if ox1 <= creature.position[0] <= ox2 and oy1 <= creature.position[1] <= oy2:
                # Bounce back
                creature.heading = np.pi - creature.heading
                creature.position[0] = ox1 - 5 if creature.position[0] < (ox1 + ox2) / 2 else ox2 + 5

        # Alignment bonus
        if creature.nearest_food_pos is not None:
            alignment_bonus += (1.0 - abs(obs[1])) * 0.1

        # Move predators
        for p in predators:
            diff = creature.position - p["pos"]
            dist = np.linalg.norm(diff)
            if dist <= p["vision"]:
                target_a = np.arctan2(diff[1], diff[0])
                diff_a = target_a - p["heading"]
                while diff_a > np.pi: diff_a -= 2 * np.pi
                while diff_a < -np.pi: diff_a += 2 * np.pi
                p["heading"] += np.clip(diff_a, -0.14, 0.14)

            p["pos"][0] += p["speed"] * np.cos(p["heading"])
            p["pos"][1] += p["speed"] * np.sin(p["heading"])

            # Boundary bounce
            if p["pos"][0] <= 15 or p["pos"][0] >= env.arena_width - 15: p["heading"] = np.pi - p["heading"]
            if p["pos"][1] <= 15 or p["pos"][1] >= env.arena_height - 15: p["heading"] = -p["heading"]

            if np.linalg.norm(p["pos"] - creature.position) <= 16.0:
                creature.kill()
                died_pred = True
                break

        # Food eating
        dists_f = np.linalg.norm(food_positions - creature.position, axis=1)
        eaten = np.where(dists_f <= 12.0)[0]
        for f_idx in eaten:
            creature.eat(40.0)
            food_positions[f_idx] = np.random.uniform([40, 50], [env.arena_width - 40, env.arena_height - 40])

    fitness = (creature.food_eaten * 40.0) + (creature.age * 0.15) + alignment_bonus - (50.0 if died_pred else 0.0)

    return {
        "fitness": max(0.0, fitness),
        "food_eaten": creature.food_eaten,
        "lifespan": creature.age,
        "survived": (not died_pred and creature.age >= max_steps),
        "died_pred": died_pred,
    }


def evaluate_brain_on_environments(brain: NeuralNet, environments: dict, num_seeds: int = 5) -> dict:
    results = {}
    for env_key, env in environments.items():
        fits, foods, survs = [], [], []
        for s in range(num_seeds):
            res = simulate_single_trial(brain, env, seed=500 + s * 73)
            fits.append(res["fitness"])
            foods.append(res["food_eaten"])
            survs.append(1.0 if res["survived"] else 0.0)

        results[env_key] = {
            "name": env.name,
            "fit_mean": float(np.mean(fits)),
            "fit_std": float(np.std(fits)),
            "food_mean": float(np.mean(foods)),
            "surv_rate": float(np.mean(survs)) * 100.0,
        }
    return results


def plot_generalization_comparison(all_results: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_DARK)
    ax1.set_facecolor(CARD_DARK)
    ax2.set_facecolor(CARD_DARK)

    env_keys = ["meadow", "tiger_den", "barren_desert", "labyrinth"]
    env_labels = ["1. Meadow\n(Train)", "2. Tiger Den\n(5 Tigers)", "3. Desert\n(10 Grass)", "4. Labyrinth\n(Walls)"]

    x = np.arange(len(env_keys))
    width = 0.26

    # 1. Plot Fitness across Worlds
    colors = {"Evolved Champion Brain": "#f1c40f", "Hand-Tuned Brain": "#2ecc71", "Random Brain": "#e74c3c"}

    for idx, (brain_name, res) in enumerate(all_results.items()):
        means = [res[k]["fit_mean"] for k in env_keys]
        stds = [res[k]["fit_std"] for k in env_keys]
        ax1.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=4, label=brain_name, color=colors.get(brain_name, "#3498db"), alpha=0.88, edgecolor="#ffffff", linewidth=0.6)

    ax1.set_title("Generalization Benchmark: Fitness Across 4 Worlds", fontsize=12, fontweight="bold", color="#f8fafc")
    ax1.set_xticks(x)
    ax1.set_xticklabels(env_labels, color=TEXT_COLOR, fontsize=9)
    ax1.set_ylabel("Mean Fitness Score (μ ± σ)", color=TEXT_COLOR, fontsize=10)
    ax1.tick_params(colors=TEXT_COLOR)
    ax1.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax1.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    # 2. Plot Food Eaten across Worlds
    for idx, (brain_name, res) in enumerate(all_results.items()):
        foods = [res[k]["food_mean"] for k in env_keys]
        ax2.bar(x + (idx - 1) * width, foods, width, label=brain_name, color=colors.get(brain_name, "#3498db"), alpha=0.88, edgecolor="#ffffff", linewidth=0.6)

    ax2.set_title("Foraging Ability (Grass Eaten) Across Worlds", fontsize=12, fontweight="bold", color="#f8fafc")
    ax2.set_xticks(x)
    ax2.set_xticklabels(env_labels, color=TEXT_COLOR, fontsize=9)
    ax2.set_ylabel("Average Grass Units Eaten", color=TEXT_COLOR, fontsize=10)
    ax2.tick_params(colors=TEXT_COLOR)
    ax2.grid(True, linestyle="--", alpha=0.4, color="#2d3748")
    ax2.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5)

    p = os.path.join(output_dir, "phase_09_generalization_benchmark.png")
    plt.tight_layout()
    plt.savefig(p, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p}")


def main():
    print("=" * 80)
    print("PHASE 09: GENERALIZATION & OVERFITTING BENCHMARK (Testing 4 Unseen Worlds)")
    print("=" * 80)

    environments = get_world_environments()

    # Load Evolved Champion Brain
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
    evolved_brain = NeuralNet(8, 8, 2)
    if os.path.exists(checkpoint_path):
        weights = np.load(checkpoint_path)
        evolved_brain.set_weights_flat(weights)
        print(f" -> Loaded Evolved Champion Brain Checkpoint ({len(weights)} weights)")
    else:
        print(" -> Warning: No checkpoint found, generating default brain.")

    hand_tuned_brain = create_hand_tuned_brain()
    random_brain = NeuralNet(8, 8, 2)

    brains = {
        "Evolved Champion Brain": evolved_brain,
        "Hand-Tuned Brain": hand_tuned_brain,
        "Random Brain": random_brain,
    }

    all_results = {}
    for b_name, b_net in brains.items():
        print(f"\nEvaluating: {b_name} across 4 worlds (5 seeds each)...")
        res = evaluate_brain_on_environments(b_net, environments, num_seeds=5)
        all_results[b_name] = res

    # Print Table
    print("\n" + "=" * 95)
    print(f"{'Brain Architecture':<24} | {'Environment':<28} | {'Fitness (μ±σ)':<15} | {'Grass':<7} | {'Survival'}")
    print("-" * 95)
    for b_name, res in all_results.items():
        for env_k, env_stat in res.items():
            print(f"{b_name:<24} | {env_stat['name']:<28} | {env_stat['fit_mean']:5.1f} ± {env_stat['fit_std']:4.1f}   | {env_stat['food_mean']:<7.1f} | {env_stat['surv_rate']:.0f}%")
        print("-" * 95)

    # Compute Generalization Gap for Evolved Brain
    ev_res = all_results["Evolved Champion Brain"]
    train_fit = ev_res["meadow"]["fit_mean"]
    test_fits = [ev_res["tiger_den"]["fit_mean"], ev_res["barren_desert"]["fit_mean"], ev_res["labyrinth"]["fit_mean"]]
    mean_test_fit = float(np.mean(test_fits))
    gen_gap = train_fit - mean_test_fit
    overfitting_ratio = (gen_gap / train_fit) * 100.0 if train_fit > 0 else 0.0

    print("\n" + "=" * 80)
    print("📊 GENERALIZATION GAP & OVERFITTING ANALYSIS (Evolved Champion Brain)")
    print("=" * 80)
    print(f"  Training World Fitness (Meadow):     {train_fit:6.1f}")
    print(f"  Mean Test Worlds Fitness:           {mean_test_fit:6.1f}")
    print(f"  Generalization Gap (Train - Test):  {gen_gap:6.1f} points")
    print(f"  Overfitting Ratio:                  {overfitting_ratio:5.1f}%")
    if overfitting_ratio < 30.0:
        print("  Verdict: HIGH GENERALIZATION (Brain learned robust general principles!)")
    elif overfitting_ratio < 60.0:
        print("  Verdict: MODERATE OVERFITTING (Performs well, but drops in extreme worlds)")
    else:
        print("  Verdict: SEVERE OVERFITTING (Brain memorized World A conditions)")
    print("=" * 80)

    # Generate Plots
    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\nGENERATING PHASE 09 PUBLICATION PLOTS TO `plots/`...")
    plot_generalization_comparison(all_results, plots_dir)


if __name__ == "__main__":
    main()
