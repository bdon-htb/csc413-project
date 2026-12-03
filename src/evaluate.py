import argparse
import csv
import time
import random
from pathlib import Path
from collections import defaultdict, Counter

import torch
from tokenizers import Tokenizer

import dataset_schema as schema
from cfg import DEFAULT_DATA_PATH
from dungeon import Dungeon
import dungeon_analysis as da
from description import create_description
from model import DungeonTransformer
from generate import generate_dungeon, load_model

FEATURE_CATEGORIES = [
    "room_count",
    "floor_coverage",
    "room_size",
    "aspect_ratio",
    "room_size_variation",
]


def evaluate_dungeon(dungeon: Dungeon) -> dict:
    rooms = da.detect_rooms(dungeon)

    return {
        "connected": da.is_connected(dungeon),
        "valid_boundary": da.has_valid_boundary(dungeon),
        "room_count": len(rooms),
        "floor_ratio": da.floor_ratio(dungeon),
        "average_room_size": da.average_room_size(rooms),
        "average_room_aspect_ratio": da.average_room_aspect_ratio(rooms),
        "room_size_variation": da.room_size_variation(rooms),
    }


def get_feature_category(feature: str) -> str:
    if feature.split()[0].isdigit():
        return "room_count"

    if feature.endswith("floor coverage"):
        return "floor_coverage"

    if feature.endswith("room sizes"):
        return "room_size_variation"

    if feature in ("small rooms", "medium rooms", "large rooms"):
        return "room_size"

    if feature in (
        "square rooms",
        "moderately elongated rooms",
        "elongated rooms",
    ):
        return "aspect_ratio"

    raise ValueError(f"Unknown feature: {feature}")


def evaluate_description(
    dungeon: Dungeon,
    description: str,
) -> dict[str, bool]:

    actual_description = create_description(dungeon)

    expected_features = [
        feature.strip().lower()
        for feature in description.split(",")
    ]

    actual_features = {
        feature.strip().lower()
        for feature in actual_description.split(",")
    }

    return {
        get_feature_category(feature): feature in actual_features
        for feature in expected_features
    }


def evaluate_generated_dungeon(
    dungeon: Dungeon,
    description: str,
) -> dict:

    metrics = evaluate_dungeon(dungeon)
    adherence = evaluate_description(dungeon, description)

    requested_room_count = int(description.split()[0])

    return {
        "description": description,
        "actual_description": create_description(dungeon),
        "size": dungeon.width,
        **metrics,
        "requested_room_count": requested_room_count,
        "room_count_error": abs(
            metrics["room_count"] - requested_room_count
        ),
        "features_matched": sum(adherence.values()),
        "features_requested": len(adherence),
        "feature_accuracy": (
            sum(adherence.values()) / len(adherence)
        ),
        "exact_match": all(adherence.values()),
        **{
            f"{category}_match": adherence.get(category)
            for category in FEATURE_CATEGORIES
        },
        "layout": dungeon.grid.tobytes().hex(),
    }


def evaluate_sample(
    model: DungeonTransformer,
    tokenizer: Tokenizer,
    description: str,
    size: int,
    device: torch.device,
    temperature: float = 1.0,
    conditioning_description: str | None = None,
) -> dict:

    if conditioning_description is None:
        conditioning_description = description

    dungeon = generate_dungeon(
        model=model,
        tokenizer=tokenizer,
        description=conditioning_description,
        size=size,
        device=device,
        temperature=temperature,
    )

    return {
        **evaluate_generated_dungeon(dungeon, description),
        "conditioning_description": conditioning_description,
        "temperature": temperature,
    }


def calculate_feature_accuracy(
    results: list[dict],
    category: str,
) -> float | None:

    matches = [
        r[f"{category}_match"]
        for r in results
        if r[f"{category}_match"] is not None
    ]

    if not matches:
        return None

    return sum(matches) / len(matches)


def calculate_conditional_diversity(
    results: list[dict],
) -> float | None:

    groups = defaultdict(list)

    for result in results:
        key = (result["description"], result["size"])
        groups[key].append(result["layout"])

    scores = []

    for layouts in groups.values():
        if len(layouts) < 2:
            continue

        diversity = len(set(layouts)) / len(layouts)
        scores.append(diversity)

    if not scores:
        return None

    return sum(scores) / len(scores)


def summarize_results(results: list[dict]) -> dict:
    count = len(results)

    if count == 0:
        raise ValueError("No evaluation results.")

    return {
        "samples": count,
        "connectivity_rate": sum(
            r["connected"] for r in results
        ) / count,
        "boundary_validity_rate": sum(
            r["valid_boundary"] for r in results
        ) / count,
        "room_count_mae": sum(
            r["room_count_error"] for r in results
        ) / count,
        "mean_feature_accuracy": sum(
            r["feature_accuracy"] for r in results
        ) / count,
        "exact_match_rate": sum(
            r["exact_match"] for r in results
        ) / count,
        "diversity": len({
            (r["size"], r["layout"]) for r in results
        }) / count,
        "conditional_diversity": calculate_conditional_diversity(results),
        **{
            f"{category}_accuracy": calculate_feature_accuracy(
                results, category
            )
            for category in FEATURE_CATEGORIES
        },
    }


def save_room_count_confusion_matrix(
    results: list[dict],
    path: Path,
) -> None:

    counts = Counter(
        (r["requested_room_count"], r["room_count"])
        for r in results
    )

    requested_counts = sorted({
        r["requested_room_count"] for r in results
    })

    generated_counts = sorted({
        r["room_count"] for r in results
    })

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "requested/generated",
            *generated_counts,
        ])

        for requested in requested_counts:
            writer.writerow([
                requested,
                *[
                    counts[(requested, generated)]
                    for generated in generated_counts
                ],
            ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/baseline/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/baseline_valid"))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--shuffle-descriptions", action="store_true")

    args = parser.parse_args()

    data_path = args.data
    splits_path = data_path / "splits"

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(
        str(data_path / "tokenizer.json")
    )

    model = load_model(args.checkpoint, device)

    # Load test descriptions from the selected splits.
    with open(
        splits_path / f"{args.split}.csv",
        encoding="utf-8",
    ) as file:
        samples = list(csv.DictReader(file))

    if args.limit is not None:
        samples = samples[:args.limit]

    if not samples:
        raise ValueError("No evaluation samples.")

    conditioning_descriptions = [
        sample[schema.DESCRIPTION]
        for sample in samples
    ]

    if args.shuffle_descriptions:
        rng = random.Random(args.seed)
        rng.shuffle(conditioning_descriptions)

    results = []
    start_time = time.perf_counter()

    # Generate and evaluate dungeons.
    for i, sample in enumerate(samples):
        result = evaluate_sample(
            model=model,
            tokenizer=tokenizer,
            description=sample[schema.DESCRIPTION],
            size=int(sample[schema.WIDTH]),
            device=device,
            temperature=args.temperature,
            conditioning_description=conditioning_descriptions[i],
        )

        results.append(result)

        print(
            f"Evaluated {i + 1}/{len(samples)}",
            flush=True,
        )

    # Calculate aggregate metrics.
    summary = summarize_results(results)
    summary["split"] = args.split
    summary["temperature"] = args.temperature
    summary["seed"] = args.seed
    summary["duration"] = time.perf_counter() - start_time
    summary["dataset"] = str(data_path)
    summary["shuffled_conditioning"] = args.shuffle_descriptions

    args.output.mkdir(parents=True, exist_ok=True)

    # Save individual results.
    with open(
        args.output / "results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    # Save aggregate results.
    with open(
        args.output / "summary.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys()),
        )

        writer.writeheader()
        writer.writerow(summary)

    print("\nEvaluation summary:")

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    save_room_count_confusion_matrix(
        results,
        args.output / "room_count_confusion.csv",
    )


if __name__ == "__main__":
    main()