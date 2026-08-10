"""
Phase 08: Neuroevolution Training & Benchmark Pipeline

Evolves 90-weight neural brains autonomously through Genetic Algorithms.
Saves champion checkpoints and generates publication-grade training plots.
"""

import os
import sys
import argparse
import warnings
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Module path imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_07_neural_networks")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "phase_03_fitness")))

from neural_creature import NeuralCreature
from neuro_population import NeuroPopulation
from neuro_world_sim import NeuroWorldSim
from fitness_functions import FitnessComposite


def plot_neuroevolution_results(history: list, champion_weights: np.ndarray, output_dir: str):
    """Generates and exports 3 high-aesthetic charts for Phase 08."""
    os.makedirs(output_dir, exist_ok=True)
    gens = [h["generation"] for h in history]
    bests = [h["best_fitness"] for h in history]
    means = [h["avg_fitness"] for h in history]
    stds = [h["std_fitness"] for h in history]
    foods = [h["total_food_eaten"] for h in history]
    deaths = [h["predator_deaths"] for h in history]

    BG_DARK = "#141721"
    CARD_DARK = "#1c202d"
    TEXT_COLOR = "#e2e8f0"

    # 1. Fitness Learning Curve
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG_DARK)
    ax.set_facecolor(CARD_DARK)
    ax.fill_between(gens, np.maximum(0, np.array(means) - np.array(stds)), np.array(means) + np.array(stds), color="#3498db", alpha=0.22, label="Population Spread (±1σ)")
    ax.plot(gens, bests, color="#f1c40f", linewidth=2.8, marker="o", markersize=3, label="Champion Brain Fitness")
    ax.plot(gens, means, color="#3498db", linewidth=2.2, marker="s", markersize=2.5, label="Population Mean (μ)")
    ax.set_title("Phase 08: Neuroevolution Learning Curve (90-Knob Brain Across Generations)", fontsize=13, fontweight="bold", color="#f8fafc")
    ax.set_xlabel("Generation", fontsize=10, color=TEXT_COLOR)
    ax.set_ylabel("Fitness Score", fontsize=10, color=TEXT_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5, color="#2d3748")
    ax.tick_params(colors=TEXT_COLOR)
    ax.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, loc="upper left")
    p1 = os.path.join(output_dir, "phase_08_neuroevolution_learning_curve.png")
    plt.tight_layout()
    plt.savefig(p1, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p1}")

    # 2. Foraging vs Tiger Mortalities
    fig, ax1 = plt.subplots(figsize=(11, 6), facecolor=BG_DARK)
    ax1.set_facecolor(CARD_DARK)
    ax2 = ax1.twinx()

    line1 = ax1.plot(gens, foods, color="#2ecc71", linewidth=2.5, marker="^", markersize=3, label="Total Grass Eaten (Foraging)")
    line2 = ax2.plot(gens, deaths, color="#e74c3c", linewidth=2.2, marker="x", markersize=3, linestyle="--", label="Tiger Mortalities")

    ax1.set_title("Phase 08: Foraging Success vs. Tiger Mortalities Across Evolution", fontsize=13, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Generation", fontsize=10, color=TEXT_COLOR)
    ax1.set_ylabel("Grass Units Consumed", fontsize=10, color="#2ecc71")
    ax2.set_ylabel("Tiger Deaths Count", fontsize=10, color="#e74c3c")
    ax1.tick_params(colors=TEXT_COLOR)
    ax2.tick_params(colors=TEXT_COLOR)
    ax1.grid(True, linestyle="--", linewidth=0.6, alpha=0.4, color="#2d3748")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, loc="center left")

    p2 = os.path.join(output_dir, "phase_08_grass_and_survival.png")
    plt.tight_layout()
    plt.savefig(p2, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p2}")

    # 3. Champion Brain Synapse Heatmap (W1: 8x8)
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG_DARK)
    ax.set_facecolor(CARD_DARK)
    w1_matrix = champion_weights[:64].reshape((8, 8))

    in_labels = ["Grass D", "Grass θ", "Tiger D", "Tiger θ", "Energy", "Wall X", "Wall Y", "Speed"]
    hid_labels = [f"H{i}" for i in range(8)]

    im = ax.imshow(w1_matrix, cmap="coolwarm", aspect="auto", vmin=-3.0, vmax=3.0)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=TEXT_COLOR)
    cbar.set_label("Synaptic Weight Value (w)", color=TEXT_COLOR)

    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(in_labels, rotation=45, ha="right", color=TEXT_COLOR)
    ax.set_yticklabels(hid_labels, color=TEXT_COLOR)
    ax.set_title("Evolved Champion Brain Synaptic Matrix (W1: Senses -> Hidden)", fontsize=12, fontweight="bold", color="#f8fafc", pad=12)

    p3 = os.path.join(output_dir, "phase_08_champion_synapse_matrix.png")
    plt.tight_layout()
    plt.savefig(p3, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {p3}")


def evaluate_creature_clean_trials(ind, arena_width: int, height: int, num_food: int, num_trials: int = 2, base_seed: int = 42) -> tuple:
    """Evaluates an individual neural brain across multiple clean trials to eliminate lucky spawn noise."""
    food_total = 0
    lifespan_total = 0
    died_pred_count = 0
    alignment_bonus_total = 0.0

    calc = FitnessComposite()

    for t in range(num_trials):
        seed = base_seed + t * 97
        np.random.seed(seed)

        start_pos = np.array([arena_width / 2.0, height / 2.0])
        creature = NeuralCreature(position=start_pos, brain=ind.brain, name=ind.display_name)

        food_pos = np.random.uniform([40, 50], [arena_width - 40, height - 40], size=(num_food, 2))
        predators = [
            # 2 predators
            type("Pred", (), {
                "position": np.random.uniform([50, 50], [arena_width - 50, height - 50]),
                "heading": np.random.uniform(-3.14, 3.14),
                "speed": 2.4,
                "vision": 220.0,
                "hunt": lambda self, c_pos: self._hunt(c_pos, arena_width, height),
                "_hunt": lambda self, c_pos, aw, ah: self._step_pred(c_pos, aw, ah)
            })()
            for _ in range(2)
        ]
        for p in predators:
            def make_step_pred(pred_obj):
                def _step(c_pos, aw, ah):
                    if len(c_pos) > 0:
                        diff = c_pos[0] - pred_obj.position
                        dist = np.linalg.norm(diff)
                        if dist <= pred_obj.vision:
                            target_a = np.arctan2(diff[1], diff[0])
                            diff_a = target_a - pred_obj.heading
                            while diff_a > np.pi: diff_a -= 2 * np.pi
                            while diff_a < -np.pi: diff_a += 2 * np.pi
                            pred_obj.heading += np.clip(diff_a, -0.12, 0.12)
                    pred_obj.position[0] += pred_obj.speed * np.cos(pred_obj.heading)
                    pred_obj.position[1] += pred_obj.speed * np.sin(pred_obj.heading)
                    # bounce
                    if pred_obj.position[0] <= 15 or pred_obj.position[0] >= aw - 15: pred_obj.heading = np.pi - pred_obj.heading
                    if pred_obj.position[1] <= 15 or pred_obj.position[1] >= ah - 15: pred_obj.heading = -pred_obj.heading
                return _step
            p._step_pred = make_step_pred(p)

        died_pred = False
        alignment_score = 0.0

        for step in range(500):
            if not creature.is_alive:
                break

            p_pos = np.array([p.position for p in predators])
            obs = creature.sense(food_pos, p_pos, arena_width, height)
            creature.act(arena_width, height)

            # Alignment reward: bonus for facing towards visible food
            if creature.nearest_food_pos is not None:
                angle_offset = abs(obs[1])  # in [0, 1]
                alignment_score += (1.0 - angle_offset) * 0.1

            # Predator hunt & kill
            for p in predators:
                p._step_pred(np.array([creature.position]), arena_width, height)
                if np.linalg.norm(p.position - creature.position) <= 16.0:
                    creature.kill()
                    died_pred = True
                    break

            # Food eating
            dists_f = np.linalg.norm(food_pos - creature.position, axis=1)
            eaten = np.where(dists_f <= 12.0)[0]
            for f_idx in eaten:
                creature.eat(40.0)
                food_pos[f_idx] = np.random.uniform([40, 50], [arena_width - 40, height - 40])

        food_total += creature.food_eaten
        lifespan_total += creature.age
        died_pred_count += 1 if died_pred else 0
        alignment_bonus_total += alignment_score

    avg_food = food_total / num_trials
    avg_life = lifespan_total / num_trials
    raw_fitness = (avg_food * 40.0) + (avg_life * 0.15) + (alignment_bonus_total / num_trials) - (50.0 * (died_pred_count / num_trials))

    return max(0.0, raw_fitness), avg_food, avg_life, (died_pred_count > 0)


def run_neuro_generation(
    pop: NeuroPopulation,
    sim: NeuroWorldSim,
    max_steps: int = 500,
    visual: bool = True,
    seed: int = 42,
    prev_stats: dict = None,
) -> tuple:
    np.random.seed(seed)

    if visual:
        creatures = []
        for ind in pop.individuals:
            start_pos = np.random.uniform([50, 60], [sim.arena_width - 50, sim.height - 50])
            c = NeuralCreature(position=start_pos, brain=ind.brain, name=ind.display_name)
            creatures.append(c)

        sim.reset_generation(creatures, seed=seed)
        running = True

        for step in range(1, max_steps + 1):
            running, skip_gen = sim.handle_events()
            if not running or skip_gen:
                break

            sim.step()
            sim.render(gen_num=pop.generation, step_num=step, max_steps=max_steps, prev_stats=prev_stats)

            if all(not c.is_alive for c in creatures):
                break

        for i, ind in enumerate(pop.individuals):
            c = creatures[i]
            metrics = {
                "food_eaten": c.food_eaten,
                "lifespan": c.age,
                "distance_traveled": float(c.age * 2.5),
                "died_by_predator": not c.is_alive and c.energy <= 0.0 and c.age < max_steps,
            }
            ind.fitness = pop.fitness_calculator.calculate(metrics)
            ind.food_eaten = c.food_eaten
            ind.lifespan = c.age
            ind.died_by_predator = metrics["died_by_predator"]

        elites, stats = pop.rank_and_select()
        return stats, elites, running
    else:
        # Fast clean multi-trial evaluation for headless training
        for ind in pop.individuals:
            fit, food, life, died_pred = evaluate_creature_clean_trials(
                ind, sim.arena_width, sim.height, sim.num_food, num_trials=2, base_seed=seed
            )
            ind.fitness = fit
            ind.food_eaten = int(food)
            ind.lifespan = int(life)
            ind.died_by_predator = died_pred

        elites, stats = pop.rank_and_select()
        return stats, elites, True


def main():
    parser = argparse.ArgumentParser(description="Phase 08 Neuroevolution Training")
    parser.add_argument("--generations", type=int, default=40, help="Generations to evolve")
    parser.add_argument("--pop-size", type=int, default=32, help="Population size")
    parser.add_argument("--steps", type=int, default=500, help="Steps per generation")
    parser.add_argument("--headless", action="store_true", help="Run fast headless mode without GUI")
    args = parser.parse_args()

    print("=" * 80)
    print(f"PHASE 08: NEUROEVOLUTION (Evolving {args.pop_size} Neural Brains x {args.generations} Gens)")
    print("=" * 80)

    pop = NeuroPopulation(
        size=args.pop_size,
        elitism_count=3,
        crossover_prob=0.85,
        initial_mutation_rate=0.20,
        initial_mutation_strength=0.35,
        min_mutation_strength=0.08,
    )
    sim = NeuroWorldSim(width=1250, height=720, num_food=50, num_predators=2)

    if not args.headless:
        sim.init_render()
        print("\nInteractive Controls:")
        print(" - CLICK on any goat to inspect its 90-knob neural network firing live in the HUD!")
        print(" - [SPACE]: Skip / fast-forward generation")
        print(" - [ESC]: Stop and export plots\n")

    prev_stats = None
    try:
        for gen in range(args.generations):
            stats, elites, running = run_neuro_generation(
                pop=pop,
                sim=sim,
                max_steps=args.steps,
                visual=not args.headless,
                seed=300 + gen * 43,
                prev_stats=prev_stats,
            )
            prev_stats = stats

            if gen % 2 == 0 or gen == args.generations - 1:
                print(
                    f"Gen {pop.generation:02d}/{args.generations:02d} | Best: {stats['best_fitness']:6.1f} | Avg: {stats['avg_fitness']:5.1f} | Total Grass: {stats['total_food_eaten']:3d} | Mut σ: {stats['current_mut_strength']:.2f}"
                )
                print(f"  Champion: {stats['best_individual']}")

            if not running and not args.headless:
                break

            if gen < args.generations - 1:
                pop.evolve_next_generation(max_gens=args.generations)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    finally:
        sim.close()

    # Save Checkpoint
    checkpoint_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_neuro_brain.npy"))
    pop.save_champion_checkpoint(checkpoint_path)

    # Generate Plots
    plots_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "plots"))
    print("\n" + "=" * 80)
    print("GENERATING PHASE 08 PUBLICATION PLOTS TO `plots/`...")
    print("=" * 80)
    plot_neuroevolution_results(pop.history, pop.history[-1]["best_weights"], plots_dir)

    print("\n" + "=" * 80)
    print("🏆 DEEP NEUROEVOLUTION SUMMARY")
    print("=" * 80)
    print(f"{'Gen':<4} | {'Best Fitness':<14} | {'Avg Fitness':<14} | {'Total Grass':<12} | {'Tiger Deaths'}")
    print("-" * 80)
    for h in pop.history[::2] + ([pop.history[-1]] if len(pop.history) % 2 == 0 else []):
        print(f"{h['generation']:<4} | {h['best_fitness']:<14.1f} | {h['avg_fitness']:<14.1f} | {h['total_food_eaten']:<12} | {h['predator_deaths']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
