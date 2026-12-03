"""
AI disclosure:
ChatGPT (OpenAI) was used for background research, locating relevant
resources, explaining concepts, and assisting with debugging.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import dataset_schema as schema
from basic_bsp import basic_bsp, room_capacity, MINIMUM_ROOM_SIZE
from description import create_description


GENERATORS = {
    "basic_bsp": basic_bsp,
}

DEFAULT_DATA_PATH = Path("data")


def generate_dataset(
    algorithm: str,
    count: int,
    width: int,
    height: int,
    seed: int,
    output_dir: Path,
    min_rooms: int,
    max_rooms: int,
    min_room_size: int = MINIMUM_ROOM_SIZE,
):
    if count <= 0:
        raise ValueError("Dataset count must be positive.")

    if min_room_size <= 0:
        raise ValueError("Minimum room size must be positive.")

    if min_rooms <= 0 or max_rooms < min_rooms:
        raise ValueError("Invalid room count range.")

    if width <= 0 or height <= 0:
        raise ValueError("Dungeon dimensions must be positive.")

    capacity = room_capacity(width, height, min_room_size + 2)

    if max_rooms > capacity:
        raise ValueError(
            f"Maximum room count exceeds dungeon capacity ({capacity})."
        )

    rng = np.random.default_rng(seed)

    map_directory = output_dir / "maps"
    map_directory.mkdir(parents=True, exist_ok=True)

    generator = GENERATORS[algorithm]

    with open(output_dir / "metadata.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=schema.FIELD_NAMES)
        writer.writeheader()

        for i in range(count):
            target_room_count = int(rng.integers(min_rooms, max_rooms + 1))

            dungeon = generator(
                width,
                height,
                seed=seed + i,
                target_room_count=target_room_count,
                min_room_size=min_room_size,
            )

            filename = f"map_{i:06d}.npy"
            map_path = map_directory / filename

            np.save(map_path, dungeon.grid)

            dungeon.metadata[schema.MAP_FILE_PATH] = (
                Path("maps") / filename
            ).as_posix()

            dungeon.metadata[schema.DESCRIPTION] = create_description(dungeon)

            writer.writerow(dungeon.metadata)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic dungeon dataset."
    )

    parser.add_argument(
        "--algorithm",
        choices=GENERATORS.keys(),
        default="basic_bsp",
        help="Dungeon generation algorithm."
    )

    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Number of dungeons to generate."
    )

    parser.add_argument("--width", type=int, default=40)
    parser.add_argument("--height", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_DATA_PATH))
    parser.add_argument("--min-rooms", type=int, default=1)
    parser.add_argument("--max-rooms", type=int, default=4)
    parser.add_argument("--min-room-size", type=int, default=MINIMUM_ROOM_SIZE)

    args = parser.parse_args()

    generate_dataset(
        algorithm=args.algorithm,
        count=args.count,
        width=args.width,
        height=args.height,
        seed=args.seed,
        output_dir=args.output,
        min_rooms=args.min_rooms,
        max_rooms=args.max_rooms,
        min_room_size=args.min_room_size,
    )


if __name__ == '__main__':
    main()