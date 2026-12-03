import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

import dataset_schema as schema
from dungeon import Dungeon
from dungeon_analysis import detect_rooms


DATA_PATH = Path("data")


def test_room_detection(data_path: Path):
    total = 0
    correct = 0
    absolute_error = 0

    statistics = defaultdict(lambda: {"total": 0, "correct": 0})

    with open(data_path / "metadata.csv", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            map_path = data_path / row[schema.MAP_FILE_PATH]
            grid = np.load(map_path)

            dungeon = Dungeon(grid=grid, metadata=row)

            expected = int(row[schema.ROOM_COUNT])
            detected = len(detect_rooms(dungeon))

            total += 1
            absolute_error += abs(expected - detected)
            statistics[expected]["total"] += 1

            if expected == detected:
                correct += 1
                statistics[expected]["correct"] += 1
            else:
                print(
                    f"{map_path.name}: "
                    f"expected {expected}, detected {detected}"
                )

    if total == 0:
        print("Dataset is empty.")
        return

    print("\nOverall Results")
    print("-" * 40)
    print(f"Total dungeons:      {total}")
    print(f"Correct detections:  {correct}")
    print(f"Incorrect detections: {total - correct}")
    print(f"Accuracy:            {correct / total:.2%}")
    print(f"Mean absolute error: {absolute_error / total:.4f}")

    print("\nAccuracy by Room Count")
    print("-" * 40)

    for room_count, stats in sorted(statistics.items()):
        accuracy = stats["correct"] / stats["total"]

        print(
            f"{room_count} room(s): "
            f"{stats['correct']}/{stats['total']} "
            f"({accuracy:.2%})"
        )


if __name__ == "__main__":
    test_room_detection(DATA_PATH)