import numpy as np


class Genome:
    """
    Encapsulates a creature's genetic parameters as a 6-dimensional vector in [0, 1]^6.

    Parameters:
    - speed_gene (0.0 - 1.0): Max movement velocity [1.0 to 4.8 px/frame]
    - turn_gene (0.0 - 1.0): Max turning rate per frame [0.05 to 0.35 rad]
    - vision_gene (0.0 - 1.0): Sensory visual perception radius [35.0 to 220.0 px]
    - attraction_gene (0.0 - 1.0): Food attraction vs repulsion [-1.0 to 1.0]
    - fear_gene (0.0 - 1.0): Predator evasion / fear response [0.0 to 2.0]
    - efficiency_gene (0.0 - 1.0): Metabolic efficiency factor [0.5 to 1.5]
    """

    GENE_NAMES = [
        "speed",
        "turn_rate",
        "vision_radius",
        "food_attraction",
        "predator_fear",
        "energy_efficiency",
    ]

    def __init__(self, genes: np.ndarray = None):
        if genes is None:
            self.genes = np.random.uniform(0.0, 1.0, size=(6,))
        else:
            # Pad to 6 if 5 provided for backward compatibility
            genes_arr = np.array(genes, dtype=np.float64)
            if len(genes_arr) == 5:
                genes_arr = np.append(genes_arr, 0.7)  # default moderate fear
            self.genes = np.clip(genes_arr[:6], 0.0, 1.0)

    @property
    def speed(self) -> float:
        """Decodes to max velocity magnitude: 1.0 to 4.8 pixels/frame."""
        return float(1.0 + self.genes[0] * 3.8)

    @property
    def max_turn(self) -> float:
        """Decodes to max turn angle per frame in radians: 0.05 to 0.35 rad."""
        return float(0.05 + self.genes[1] * 0.30)

    @property
    def vision_radius(self) -> float:
        """Decodes to sensory perception distance: 35.0 to 220.0 pixels."""
        return float(35.0 + self.genes[2] * 185.0)

    @property
    def food_attraction(self) -> float:
        """Decodes to food attraction weight: -1.0 (fear/repulsion) to +1.0 (strong attraction)."""
        return float((self.genes[3] * 2.0) - 1.0)

    @property
    def predator_fear(self) -> float:
        """Decodes to predator evasion multiplier: 0.0 (fearless/oblivious) to 2.0 (high panic)."""
        return float(self.genes[4] * 2.0)

    @property
    def energy_efficiency(self) -> float:
        """Decodes to metabolic efficiency: higher value means less energy spent per move."""
        return float(0.5 + self.genes[5] * 1.0)

    def calculate_energy_cost(self, actual_speed: float) -> float:
        """
        Calculates metabolic energy expended this time step.
        - Resting basal metabolism: 0.08
        - Kinetic cost: quadratic in speed, inversely proportional to efficiency
        - Sensory cost: linear in vision radius
        """
        base_cost = 0.08
        kinetic_cost = 0.028 * (actual_speed ** 2) / self.energy_efficiency
        sensory_cost = 0.0003 * self.vision_radius
        return base_cost + kinetic_cost + sensory_cost

    def to_vector(self) -> np.ndarray:
        return self.genes.copy()

    def __repr__(self) -> str:
        vals = ", ".join(f"{name}={val:.2f}" for name, val in zip(self.GENE_NAMES, self.genes))
        return f"Genome({vals})"
