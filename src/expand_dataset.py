import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

import dataset_schema as schema
from cfg import DEFAULT_DATA_PATH


def read_metadata(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_metadata(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=schema.FIELD_NAMES,
        )

        writer.writeheader()
        writer.writerows(rows)


def get_map_key(grid: np.ndarray) -> tuple:
    return (grid.shape, grid.tobytes())


def expand_dataset(
    original_path: Path,
    additional_path: Path,
    output_path: Path,
) -> None:

    if output_path.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_path}"
        )

    train = read_metadata(
        original_path / "splits" / "train.csv"
    )

    valid = read_metadata(
        original_path / "splits" / "valid.csv"
    )

    test = read_metadata(
        original_path / "splits" / "test.csv"
    )

    additional = read_metadata(
        additional_path / "metadata.csv"
    )

    # Record every existing layout.
    seen = set()

    for row in train + valid + test:
        grid = np.load(
            original_path / row[schema.MAP_FILE_PATH]
        )

        seen.add(get_map_key(grid))

    # Copy the original dataset.
    shutil.copytree(original_path, output_path)

    added = 0
    duplicates = 0

    for i, row in enumerate(additional):
        grid = np.load(
            additional_path / row[schema.MAP_FILE_PATH]
        )

        key = get_map_key(grid)

        if key in seen:
            duplicates += 1
            continue

        seen.add(key)

        # Use a distinct filename to avoid collisions.
        filename = f"expanded_{i:06d}.npy"
        relative_path = Path("maps") / filename

        np.save(output_path / relative_path, grid)

        row = row.copy()
        row[schema.MAP_FILE_PATH] = relative_path.as_posix()

        train.append(row)
        added += 1

    # Update the training split.
    write_metadata(
        train,
        output_path / "splits" / "train.csv",
    )

    # Update the complete dataset metadata.
    write_metadata(
        train + valid + test,
        output_path / "metadata.csv",
    )

    print(f"Additional samples: {len(additional)}")
    print(f"Duplicates removed: {duplicates}")
    print(f"New training samples: {added}")
    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(valid)}")
    print(f"Test samples: {len(test)}")
    print(f"Total samples: {len(train) + len(valid) + len(test)}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original",
        type=Path,
        default=DEFAULT_DATA_PATH,
    )

    parser.add_argument(
        "--additional",
        type=Path,
        default=Path("data_additional"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data_expanded"),
    )

    args = parser.parse_args()

    expand_dataset(
        original_path=args.original,
        additional_path=args.additional,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()