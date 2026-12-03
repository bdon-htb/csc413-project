import argparse
import csv
import time
from pathlib import Path

import numpy as np

import dataset_schema as schema

from cfg import DEFAULT_DATA_PATH
from basic_bsp import basic_bsp, room_capacity, MINIMUM_ROOM_SIZE

from evaluate import (
    evaluate_generated_dungeon,
    summarize_results,
    save_room_count_confusion_matrix,
)


def evaluate_procedural_sample(
    description: str,
    size: int,
    rng: np.random.Generator,
    conditioned: bool,
    min_room_size: int = MINIMUM_ROOM_SIZE,
) -> dict:

    requested_room_count = int(description.split()[0])

    if conditioned:
        target_room_count = requested_room_count

    else:
        capacity = room_capacity(
            size,
            size,
            min_room_size + 2,
        )

        target_room_count = int(
            rng.integers(1, capacity + 1)
        )

    seed = int(rng.integers(0, 2**32))

    dungeon = basic_bsp(
        width=size,
        height=size,
        seed=seed,
        target_room_count=target_room_count,
        min_room_size=min_room_size,
    )

    return {
        **evaluate_generated_dungeon(dungeon, description),
        "seed": seed,
        "target_room_count": target_room_count,
        "conditioned": conditioned,
    }


def write_csv(
    path: Path,
    rows: list[dict],
) -> None:

    if not rows:
        raise ValueError("No rows to write.")

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
    )

    parser.add_argument(
        "--split",
        choices=["train", "valid", "test"],
        default="valid",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--conditioned",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    split_path = (
        args.data / "splits" / f"{args.split}.csv"
    )

    with open(split_path, encoding="utf-8") as file:
        samples = list(csv.DictReader(file))

    if args.limit is not None:
        samples = samples[:args.limit]

    if not samples:
        raise ValueError("No evaluation samples.")

    results = []
    start_time = time.perf_counter()

    for i, sample in enumerate(samples):

        result = evaluate_procedural_sample(
            description=sample[schema.DESCRIPTION],
            size=int(sample[schema.WIDTH]),
            rng=rng,
            conditioned=args.conditioned,
        )

        results.append(result)

        print(
            f"Evaluated {i + 1}/{len(samples)}",
            flush=True,
        )

    duration = time.perf_counter() - start_time

    summary = summarize_results(results)

    summary.update({
        "split": args.split,
        "seed": args.seed,
        "duration": duration,
        "dataset": str(args.data),
        "conditioned": args.conditioned,
        "algorithm": "basic_bsp",
    })

    write_csv(
        args.output / "results.csv",
        results,
    )

    write_csv(
        args.output / "summary.csv",
        [summary],
    )

    save_room_count_confusion_matrix(
        results,
        args.output / "room_count_confusion.csv",
    )

    print("\nEvaluation summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()