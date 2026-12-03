import csv
from pathlib import Path
from collections import Counter

import numpy as np

from dungeon import Dungeon
from description import create_description
import dungeon_analysis as da
import dataset_schema as schema


DATA_PATH = Path("data")


def test_descriptions(data_path: Path):
    categories = Counter()
    descriptions = Counter()

    metrics = {
        "Floor ratio": [],
        "Average room size": [],
        "Room aspect ratio": [],
        "Room size variation": [],
    }

    with open(data_path / "metadata.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            grid = np.load(data_path / row[schema.MAP_FILE_PATH])
            dungeon = Dungeon(grid=grid, metadata=row)

            rooms = da.detect_rooms(dungeon)
            description = create_description(dungeon)

            descriptions[description] += 1
            categories.update(description.split(", "))

            metrics["Floor ratio"].append(da.floor_ratio(dungeon))

            if rooms:
                metrics["Average room size"].append(
                    da.average_room_size(rooms)
                )
                metrics["Room aspect ratio"].append(
                    da.average_room_aspect_ratio(rooms)
                )

            if len(rooms) > 1:
                metrics["Room size variation"].append(
                    da.room_size_variation(rooms)
                )

    print("\nMetric Distributions")
    print("-" * 40)

    for name, values in metrics.items():
        if not values:
            continue

        print(f"\n{name}")
        print(f"Min:             {np.min(values):.4f}")
        print(f"33rd percentile: {np.percentile(values, 33):.4f}")
        print(f"Mean:            {np.mean(values):.4f}")
        print(f"67th percentile: {np.percentile(values, 67):.4f}")
        print(f"Max:             {np.max(values):.4f}")

    print("\nDescription Category Frequencies")
    print("-" * 40)

    for category, count in categories.most_common():
        print(f"{category}: {count}")

    print("\nDescription Diversity")
    print("-" * 40)
    print(f"Total descriptions:  {sum(descriptions.values())}")
    print(f"Unique descriptions: {len(descriptions)}")

    print("\nMost Common Descriptions")
    print("-" * 40)

    for description, count in descriptions.most_common(10):
        print(f"{count:4d} | {description}")


if __name__ == "__main__":
    test_descriptions(DATA_PATH)