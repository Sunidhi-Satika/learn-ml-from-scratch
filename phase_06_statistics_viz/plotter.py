"""
Phase 06: High-Aesthetic Statistical Plotter

Renders and exports dark-mode publication-quality figures for:
1. Fitness Convergence & Variance Bands
2. 6-Gene Trait Evolution Trajectories
3. Genetic Diversity Decay
4. Multi-Seed Reproducibility Comparisons
"""

import os
from typing import List
import numpy as np

import matplotlib
matplotlib.use("Agg")  # Headless non-interactive backend
import matplotlib.pyplot as plt

from metrics_tracker import MetricsTracker


# Aesthetic Color Palette & Dark Theme Style
BG_DARK = "#141721"
CARD_DARK = "#1c202d"
TEXT_COLOR = "#e2e8f0"
GRID_COLOR = "#2d3748"

COLORS = [
    "#3498db",  # Sky Blue (Speed)
    "#9b59b6",  # Purple (Turn)
    "#f1c40f",  # Gold (Vision)
    "#2ecc71",  # Emerald (Food Attraction)
    "#e74c3c",  # Crimson (Predator Fear)
    "#e67e22",  # Amber (Efficiency)
]


def apply_dark_theme(ax, title: str, xlabel: str, ylabel: str):
    """Applies sleek dark theme styling to a matplotlib axis."""
    ax.set_facecolor(CARD_DARK)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#f8fafc", pad=10)
    ax.set_xlabel(xlabel, fontsize=10, fontweight="medium", color=TEXT_COLOR)
    ax.set_ylabel(ylabel, fontsize=10, fontweight="medium", color=TEXT_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5, color=GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#4a5568")
        spine.set_linewidth(0.8)


def plot_fitness_convergence(tracker: MetricsTracker, output_path: str):
    """
    Plots Max Fitness, Mean Fitness with +/- 1-sigma variance bands, and Min Fitness over generations.
    """
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_DARK)
    gens = tracker.generations

    bests = np.array(tracker.best_fitness)
    means = np.array(tracker.mean_fitness)
    stds = np.array(tracker.std_fitness)
    mins = np.array(tracker.min_fitness)

    # Shaded Variance Band (Mean +/- 1 Std Dev)
    ax.fill_between(
        gens,
        np.maximum(0, means - stds),
        means + stds,
        color="#3498db",
        alpha=0.22,
        label="Population Variance (Mean ± 1σ)",
    )

    # Lines
    ax.plot(gens, bests, color="#f1c40f", linewidth=2.8, marker="o", markersize=4, label="Best Fitness (Champion)")
    ax.plot(gens, means, color="#3498db", linewidth=2.2, marker="s", markersize=3.5, label="Mean Population Fitness (μ)")
    ax.plot(gens, mins, color="#e74c3c", linewidth=1.5, linestyle=":", label="Worst Fitness (Min)")

    apply_dark_theme(ax, "Phase 06: Evolutionary Fitness Convergence & Variance", "Generation", "Fitness Score")
    ax.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=9.5, loc="upper left")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {output_path}")


def plot_trait_evolution(tracker: MetricsTracker, output_path: str):
    """
    Plots the 6-gene parameter trajectories across generations in a 2x3 grid.
    Shows how natural selection shapes each individual trait's mean and diversity.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=BG_DARK)
    gens = tracker.generations
    means, stds, champs = tracker.get_gene_matrix()

    for idx, ax in enumerate(axes.flat):
        color = COLORS[idx]
        label = tracker.GENE_LABELS[idx]

        g_mean = means[:, idx]
        g_std = stds[:, idx]
        g_champ = champs[:, idx]

        # Shaded Diversity Band
        ax.fill_between(
            gens,
            np.maximum(0.0, g_mean - g_std),
            np.minimum(1.0, g_mean + g_std),
            color=color,
            alpha=0.20,
            label="Population Spread (±1σ)",
        )

        # Mean and Champion trajectory lines
        ax.plot(gens, g_mean, color=color, linewidth=2.2, marker="o", markersize=3.5, label="Population Mean (μ)")
        ax.plot(gens, g_champ, color="#ffffff", linewidth=1.6, linestyle="--", label="Champion Gene")

        ax.set_ylim(-0.05, 1.05)
        apply_dark_theme(ax, label, "Generation", "Normalized Value [0, 1]")
        ax.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8, loc="best")

    plt.suptitle("Phase 06: 6D Trait Parameter Evolution Trajectories", fontsize=15, fontweight="bold", color="#f8fafc", y=0.99)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {output_path}")


def plot_genetic_diversity(tracker: MetricsTracker, output_path: str):
    """
    Plots genetic variance/standard deviation decay over generations for all genes.
    """
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_DARK)
    gens = tracker.generations
    _, stds, _ = tracker.get_gene_matrix()

    for idx in range(6):
        color = COLORS[idx]
        label = tracker.GENE_LABELS[idx].split(" (")[0]
        ax.plot(gens, stds[:, idx], color=color, linewidth=2.0, marker="o", markersize=3, label=label)

    apply_dark_theme(ax, "Phase 06: Genetic Diversity Decay Across Traits (Gene σ)", "Generation", "Gene Standard Deviation (σ)")
    ax.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=9, loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {output_path}")


def plot_multiseed_comparison(trackers: List[MetricsTracker], output_path: str):
    """
    Compares fitness evolution across multiple independent seeds to visualize experimental variance.
    """
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG_DARK)

    seed_colors = ["#3498db", "#e74c3c", "#2ecc71", "#f1c40f", "#9b59b6"]

    all_means = []
    gens = trackers[0].generations

    for idx, tr in enumerate(trackers):
        col = seed_colors[idx % len(seed_colors)]
        bests = np.array(tr.best_fitness)
        means = np.array(tr.mean_fitness)
        all_means.append(means)

        ax.plot(gens, bests, color=col, linewidth=2.0, linestyle="-", label=f"{tr.run_label} (Seed {tr.seed}) Best")
        ax.plot(gens, means, color=col, linewidth=1.2, linestyle=":", alpha=0.7)

    # Grand ensemble average across all seeds
    grand_mean = np.mean(all_means, axis=0)
    ax.plot(gens, grand_mean, color="#ffffff", linewidth=3.0, label="Grand Mean across all Seeds", zorder=10)

    apply_dark_theme(ax, "Phase 06: Multi-Seed Reproducibility & Experimental Variance", "Generation", "Fitness Score")
    ax.legend(facecolor=CARD_DARK, edgecolor="#4a5568", labelcolor=TEXT_COLOR, fontsize=8.5, loc="upper left")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f" -> Saved: {output_path}")
