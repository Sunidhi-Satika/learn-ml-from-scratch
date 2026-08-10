"""
Phase 03: Objective Fitness Functions & Reward Formulations

Defines different fitness functions to evaluate and rank agent performance,
demonstrating Goodhart's Law and Reward Hacking.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseFitness(ABC):
    """Abstract Base Class for Fitness Functions."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def calculate(self, metrics: Dict[str, Any]) -> float:
        """
        Computes numerical scalar fitness from trial metrics.

        Available metrics:
        - 'food_eaten': int
        - 'lifespan': int (steps survived)
        - 'distance_traveled': float (total Euclidean path length)
        - 'avg_speed': float
        - 'died_by_predator': bool
        - 'final_energy': float
        """
        pass


class FitnessFoodOnly(BaseFitness):
    """
    Maximizes strictly the quantity of food consumed.
    Formula: F = food_eaten
    """

    def __init__(self):
        super().__init__(
            name="Food Only",
            description="Pure foraging objective: counts food units consumed.",
        )

    def calculate(self, metrics: Dict[str, Any]) -> float:
        return float(metrics["food_eaten"])


class FitnessSurvivalOnly(BaseFitness):
    """
    Maximizes total simulation steps survived.
    Formula: F = lifespan
    FLAW / HACK: Promotes sluggish/stationary agents that conserve energy and avoid risk.
    """

    def __init__(self):
        super().__init__(
            name="Survival Only (Hacked)",
            description="Reward Hack: Maximizes lifespan; rewards freezing and avoiding all action.",
        )

    def calculate(self, metrics: Dict[str, Any]) -> float:
        return float(metrics["lifespan"])


class FitnessSpeedOnly(BaseFitness):
    """
    Maximizes average velocity.
    Formula: F = avg_speed
    FLAW / HACK: Promotes reckless sprinters that slam into walls and ignore food/threats.
    """

    def __init__(self):
        super().__init__(
            name="Speed Only (Hacked)",
            description="Reward Hack: Maximizes speed; rewards reckless burnout.",
        )

    def calculate(self, metrics: Dict[str, Any]) -> float:
        return float(metrics["avg_speed"] * 10.0)


class FitnessComposite(BaseFitness):
    """
    Balanced multi-objective fitness function.
    Formula: F = 25 * food_eaten + 0.1 * lifespan + 0.01 * distance - 50 * died_by_predator
    """

    def __init__(self):
        super().__init__(
            name="Balanced Composite",
            description="Holistic objective balancing foraging, survival, exploration, and evasion.",
        )

    def calculate(self, metrics: Dict[str, Any]) -> float:
        food_score = 30.0 * metrics["food_eaten"]
        survival_score = 0.1 * metrics["lifespan"]
        exploration_score = 0.01 * metrics["distance_traveled"]
        predator_penalty = 60.0 if metrics["died_by_predator"] else 0.0

        raw_fitness = food_score + survival_score + exploration_score - predator_penalty
        return max(0.0, float(raw_fitness))
