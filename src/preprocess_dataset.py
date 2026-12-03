import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

import dataset_schema as schema
from cfg import DEFAULT_DATA_PATH, DEFAULT_SPLITS_PATH

TRAIN_RATIO = 0.8
VALID_RATIO = 0.1
DEFAULT_SEED = 42


def get_unique_maps(data_path: Path) -> list[dict]:
    seen = set()
    unique_maps = []

    with open(data_path / "metadata.csv", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            grid = np.load(data_path / row[schema.MAP_FILE_PATH])
            key = (grid.shape, grid.tobytes())

            if key in seen:
                continue

            seen.add(key)
            unique_maps.append(row)

    return unique_maps


def split_dataset(
    maps: list[dict],
    seed: int = DEFAULT_SEED
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)

    groups = defaultdict(list)

    for row in maps:
        groups[int(row[schema.ROOM_COUNT])].append(row)

    train = []
    valid = []
    test = []

    for group in groups.values():
        rng.shuffle(group)

        count = len(group)
        train_end = int(count * TRAIN_RATIO)
        valid_end = train_end + int(count * VALID_RATIO)

        train.extend(group[:train_end])
        valid.extend(group[train_end:valid_end])
        test.extend(group[valid_end:])

    rng.shuffle(train)
    rng.shuffle(valid)
    rng.shuffle(test)

    return train, valid, test


def write_split(maps: list[dict], path: Path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=schema.FIELD_NAMES)
        writer.writeheader()
        writer.writerows(maps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    unique_maps = get_unique_maps(args.data)
    train, valid, test = split_dataset(unique_maps, args.seed)

    args.output.mkdir(parents=True, exist_ok=True)

    write_split(train, args.output / "train.csv")
    write_split(valid, args.output / "valid.csv")
    write_split(test, args.output / "test.csv")


if __name__ == "__main__":
    main()