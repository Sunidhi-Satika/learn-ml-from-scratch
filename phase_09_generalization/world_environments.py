"""
Phase 09: Modular World Environments for Generalization Testing

Generates 4 diverse environments to test if an agent learned general intelligence
or merely overfitted to its training conditions.
"""

import math
import numpy as np
from typing import List, Dict, Tuple


class EnvironmentConfig:
    def __init__(
        self,
        name: str,
        description: str,
        arena_width: int = 850,
        arena_height: int = 700,
        num_food: int = 50,
        num_predators: int = 2,
        predator_speed: float = 2.4,
        predator_vision: float = 220.0,
        obstacles: List[Tuple[float, float, float, float]] = None,
        theme_color: Tuple[int, int, int] = (52, 152, 219),
    ):
        self.name = name
        self.description = description
        self.arena_width = arena_width
        self.arena_height = arena_height
        self.num_food = num_food
        self.num_predators = num_predators
        self.predator_speed = predator_speed
        self.predator_vision = predator_vision
        self.obstacles = obstacles if obstacles is not None else []
        self.theme_color = theme_color


def get_world_environments() -> Dict[str, EnvironmentConfig]:
    """Returns the 4 standard benchmark environments."""
    return {
        "meadow": EnvironmentConfig(
            name="1. The Training Meadow (Baseline)",
            description="Training conditions: 50 grass, 2 normal tigers (Speed 2.4).",
            arena_width=850,
            arena_height=700,
            num_food=50,
            num_predators=2,
            predator_speed=2.4,
            theme_color=(46, 204, 113),
        ),
        "tiger_den": EnvironmentConfig(
            name="2. The Tiger Den (High Threat)",
            description="5 Fast Aggressive Tigers (Speed 3.2). Tests extreme predator evasion.",
            arena_width=850,
            arena_height=700,
            num_food=40,
            num_predators=5,
            predator_speed=3.2,
            predator_vision=260.0,
            theme_color=(231, 76, 60),
        ),
        "barren_desert": EnvironmentConfig(
            name="3. The Barren Desert (Extreme Scarcity)",
            description="Only 10 sparse grass pieces in a vast field. Tests long-range search & stamina.",
            arena_width=920,
            arena_height=720,
            num_food=10,
            num_predators=1,
            predator_speed=2.0,
            theme_color=(241, 196, 15),
        ),
        "labyrinth": EnvironmentConfig(
            name="4. The Labyrinth (Obstacles & Traps)",
            description="2 Interior barrier walls. Tests navigation around corners without getting trapped.",
            arena_width=850,
            arena_height=700,
            num_food=45,
            num_predators=2,
            predator_speed=2.4,
            obstacles=[
                # (x1, y1, x2, y2)
                (250, 150, 265, 550),  # Left vertical barrier
                (550, 150, 565, 550),  # Right vertical barrier
            ],
            theme_color=(155, 89, 182),
        ),
    }
