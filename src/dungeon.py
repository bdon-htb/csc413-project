from dataclasses import dataclass, field
import numpy as np

WALL = 0
FLOOR = 1

@dataclass
class Dungeon:
    """
    Represents a dungeon as a 2D NumPy array of integer tile IDs.

    Tiles are either WALL (0) or FLOOR (1).
    Grid shape is (height, width), indexed as grid[y, x].
    """
    grid: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return "\n".join(
            "".join("." if tile == FLOOR else "#" for tile in row)
            for row in self.grid
        )

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        return self.grid.shape[0]


@dataclass
class Room:
    """
    An abstract representation of a room within a dungeon.
    """
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return (
            self.x + self.width // 2,
            self.y + self.height // 2
        )