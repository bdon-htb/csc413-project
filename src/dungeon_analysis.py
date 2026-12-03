from collections import deque
import numpy as np

from dungeon import WALL, FLOOR, Dungeon, Room

def bfs(grid: np.ndarray, x: int, y: int,
        visited: set) -> list[tuple[int, int]]:

    height, width = grid.shape

    queue = deque([(x, y)])
    visited.add((x, y))

    component = []
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    while queue:
        cx, cy = queue.popleft()
        component.append((cx, cy))

        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy

            if not (0 <= nx < width and 0 <= ny < height):
                continue

            if grid[ny, nx] != FLOOR:
                continue

            if (nx, ny) in visited:
                continue

            visited.add((nx, ny))
            queue.append((nx, ny))

    return component


def detect_rooms(dungeon: Dungeon) -> list[Room]:
    grid = dungeon.grid
    eroded = np.full_like(grid, WALL)

    # Perform a morphologcal erosion to eliminate hallways
    # to compute room dimensions.

    for y in range(1, dungeon.height - 1):
        for x in range(1, dungeon.width - 1):
            kernel = grid[y-1:y+2, x-1:x+2]

            if np.all(kernel == FLOOR):
                eroded[y, x] = FLOOR

    visited = set()
    rooms = []

    for y in range(dungeon.height):
        for x in range(dungeon.width):
            if eroded[y, x] == FLOOR and (x, y) not in visited:
                component = bfs(eroded, x, y, visited)

                min_x = min(x for x, y in component) - 1
                max_x = max(x for x, y in component) + 1
                min_y = min(y for x, y in component) - 1
                max_y = max(y for x, y in component) + 1

                room = Room(
                    x=min_x,
                    y=min_y,
                    width=max_x - min_x + 1,
                    height=max_y - min_y + 1,
                )

                rooms.append(room)

    return rooms


def average_room_size(rooms: list[Room]) -> float:
    if not rooms:
        return 0.0

    return float(np.mean([
        room.width * room.height for room in rooms
    ]))


def room_size_variation(rooms: list[Room]) -> float:
    if len(rooms) < 2:
        return 0.0

    areas = [room.width * room.height for room in rooms]

    return float(np.std(areas) / np.mean(areas))


def average_room_aspect_ratio(rooms: list[Room]) -> float:
    if not rooms:
        return 0.0

    return float(np.mean([
        max(room.width, room.height) /
        min(room.width, room.height)
        for room in rooms
    ]))


def floor_ratio(dungeon: Dungeon) -> float:
    return float(np.mean(dungeon.grid == FLOOR))


def is_connected(dungeon: Dungeon) -> bool:
    grid = dungeon.grid

    floor_positions = np.argwhere(grid == FLOOR)

    if len(floor_positions) == 0:
        return False

    y, x = floor_positions[0]

    component = bfs(
        grid,
        int(x),
        int(y),
        set(),
    )

    return len(component) == len(floor_positions)


def has_valid_boundary(dungeon: Dungeon) -> bool:
    grid = dungeon.grid

    return bool(
        np.all(grid[0, :] == WALL)
        and np.all(grid[-1, :] == WALL)
        and np.all(grid[:, 0] == WALL)
        and np.all(grid[:, -1] == WALL)
    )