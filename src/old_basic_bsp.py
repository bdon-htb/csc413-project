"""
Basic BSP (Binary Space Partitioning) dungeon generator.

Generates tile-based dungeons by recursively partitioning a grid into
rectangular regions, carving rooms within the partitions, and connecting
them with corridors.

Algorithm reference:
https://roguebasin.com/index.php/Basic_BSP_Dungeon_generation

AI disclosure:
ChatGPT (OpenAI) was used for background research, locating relevant
resources, explaining concepts, and assisting with debugging.
"""

from dataclasses import dataclass
import numpy as np

from dungeon import FLOOR, WALL, Dungeon, print_dungeon
import dataset_schema as schema

ALGORITHM_NAME = "basic_bsp"
MINIMUM_PARTITION_SIZE = 8
MINIMUM_ROOM_SIZE = 4

@dataclass
class Room:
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

@dataclass
class BSPNode:
    x: int
    y: int
    width: int
    height: int

    left_child: 'BSPNode | None' = None
    right_child: 'BSPNode | None' = None
    room: Room | None = None

    @property
    def is_leaf(self) -> bool:
        return self.left_child is None and self.right_child is None


def horizontal_split(node: BSPNode, rng: np.random.Generator, min_partition_size: int) -> bool:
    if node.height >= 2 * min_partition_size:

        split = rng.integers(min_partition_size, (node.height - min_partition_size) + 1)

        node.left_child = BSPNode(node.x, node.y, node.width, split)
        node.right_child = BSPNode(node.x, node.y + split, node.width, node.height - split)

        return True
    return False


def vertical_split(node: BSPNode, rng: np.random.Generator, min_partition_size: int) -> bool:
    if node.width >= 2 * min_partition_size:

        split = rng.integers(min_partition_size, (node.width - min_partition_size) + 1)

        node.left_child = BSPNode(node.x, node.y, split, node.height)
        node.right_child = BSPNode(node.x + split, node.y, node.width - split, node.height)

        return True
    return False


def partition_grid(node: BSPNode, rng: np.random.Generator, min_partition_size: int):
    axis = rng.integers(0, 2)

    if axis == 0:
        # Try horizontal split first.
        if horizontal_split(node, rng, min_partition_size):
            assert(node.left_child is not None and node.right_child is not None)

            partition_grid(node.left_child, rng, min_partition_size)
            partition_grid(node.right_child, rng, min_partition_size)
            
        elif vertical_split(node, rng, min_partition_size):
            assert(node.left_child is not None and node.right_child is not None)

            partition_grid(node.left_child, rng, min_partition_size)
            partition_grid(node.right_child, rng, min_partition_size)
    else:
        # Try vertical split first.
        if vertical_split(node, rng, min_partition_size):
            assert(node.left_child is not None and node.right_child is not None)

            partition_grid(node.left_child, rng, min_partition_size)
            partition_grid(node.right_child, rng, min_partition_size)

        elif horizontal_split(node, rng, min_partition_size):
            assert(node.left_child is not None and node.right_child is not None)

            partition_grid(node.left_child, rng, min_partition_size)
            partition_grid(node.right_child, rng, min_partition_size)


def fill_grid(x: int, y: int, width: int, height: int, grid: np.ndarray, value: int = FLOOR):
    grid[y:y + height, x:x + width] = value


def carve_rooms(node: BSPNode, grid: np.ndarray, rng: np.random.Generator, min_room_size: int = MINIMUM_ROOM_SIZE):
    if node.is_leaf:
        # Fill the leaf region of the grid with a room. 
        # We leave at least 1 tile worth of padding around it.
        
        room_width = rng.integers(min_room_size, node.width - 1)
        room_height = rng.integers(min_room_size, node.height - 1)

        room_x = rng.integers(node.x + 1, node.x + (node.width - room_width))
        room_y = rng.integers(node.y + 1, node.y + (node.height - room_height))

        node.room = Room(room_x, room_y, room_width, room_height)
        fill_grid(room_x, room_y, room_width, room_height, grid, FLOOR)

    if node.left_child is not None:
        carve_rooms(node.left_child, grid, rng, min_room_size)
    if node.right_child is not None:
        carve_rooms(node.right_child, grid, rng, min_room_size)


def carve_corridor(start_x: int, start_y: int, end_x: int, end_y: int, grid: np.ndarray):
    # Create horizontal segment.
    x = min(start_x, end_x)
    width = abs(end_x - start_x) + 1

    fill_grid(x, start_y, width, 1, grid, value=FLOOR)

    # Create vertical segment.
    y = min(start_y, end_y)
    height = abs(end_y - start_y) + 1

    fill_grid(end_x, y, 1, height, grid, value=FLOOR)


def get_room(node: BSPNode, rng: np.random.Generator) -> Room:
    if node.is_leaf:
        assert node.room is not None
        return node.room

    assert node.left_child is not None
    assert node.right_child is not None

    child = node.left_child if rng.integers(0, 2) == 0 else node.right_child
    return get_room(child, rng)


def connect_rooms(node: BSPNode, grid: np.ndarray, rng: np.random.Generator) -> None:
    if node.is_leaf:
        return

    assert node.left_child is not None
    assert node.right_child is not None

    connect_rooms(node.left_child, grid, rng)
    connect_rooms(node.right_child, grid, rng)

    left_room = get_room(node.left_child, rng)
    right_room = get_room(node.right_child, rng)

    start_x, start_y = left_room.center
    end_x, end_y = right_room.center

    carve_corridor(start_x, start_y, end_x, end_y, grid)


def validate_parameters(
    width: int,
    height: int,
    min_partition_size: int,
    min_room_size: int
) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Dungeon dimensions must be positive.")

    if min_room_size <= 0:
        raise ValueError("Minimum room size must be positive.")

    if min_partition_size < min_room_size + 2:
        raise ValueError(
            "Minimum partition size must be at least minimum room size + 2."
        )

    if width < min_room_size + 2 or height < min_room_size + 2:
        raise ValueError(
            "Dungeon dimensions are too small to accommodate a room."
        )


def count_rooms(node: BSPNode) -> int:
    if node.is_leaf:
        return 1 if node.room is not None else 0

    assert node.left_child is not None
    assert node.right_child is not None

    return count_rooms(node.left_child) + count_rooms(node.right_child)


def basic_bsp(
        width: int, height: int, 
        seed: int, 
        min_partition_size: int = MINIMUM_PARTITION_SIZE, 
        min_room_size: int = MINIMUM_ROOM_SIZE
) -> Dungeon:

    validate_parameters(width, height, min_partition_size, min_room_size)

    rng = np.random.default_rng(seed)

    grid = np.full((height, width), WALL, dtype=np.uint8)

    root = BSPNode(0, 0, width, height)

    partition_grid(root, rng, min_partition_size)
    carve_rooms(root, grid, rng, min_room_size)
    connect_rooms(root, grid, rng)

    assert np.all(grid[0, :] == WALL)    # Top
    assert np.all(grid[-1, :] == WALL)   # Bottom
    assert np.all(grid[:, 0] == WALL)    # Left
    assert np.all(grid[:, -1] == WALL)   # Right

    metadata = {
        schema.ALGORITHM: ALGORITHM_NAME,
        schema.SEED: seed,
        schema.WIDTH: width,
        schema.HEIGHT: height,
        schema.ROOM_COUNT: count_rooms(root),
        schema.FLOOR_RATIO: float(np.mean(grid == FLOOR))
    }

    return Dungeon(grid=grid, metadata=metadata)


if __name__ == "__main__":
    dungeon = basic_bsp(40, 30, seed=42)
    print_dungeon(dungeon)