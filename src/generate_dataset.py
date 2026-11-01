import argparse
import csv
from pathlib import Path

import numpy as np

import dataset_schema as schema
from basic_bsp import basic_bsp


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
):
    if count <= 0:
        raise ValueError("Dataset count must be positive.")

    map_directory = output_dir / "maps"
    map_directory.mkdir(parents=True, exist_ok=True)

    generator = GENERATORS[algorithm]

    with open(output_dir / "metadata.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=schema.FIELD_NAMES)
        writer.writeheader()

        for i in range(count):
            dungeon = generator(width, height, seed=seed + i)

            filename = f"map_{i:06d}.npy"
            map_path = map_directory / filename

            np.save(map_path, dungeon.grid)

            dungeon.metadata[schema.MAP_FILE_PATH] = str(Path("maps") / filename)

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

    args = parser.parse_args()

    generate_dataset(
        algorithm=args.algorithm,
        count=args.count,
        width=args.width,
        height=args.height,
        seed=args.seed,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()