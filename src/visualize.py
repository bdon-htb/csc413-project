import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from textwrap import fill

import numpy as np

DEFAULT_FIGURES_PATH = Path("figures")
FIGURE_DPI = 300

OVERALL_METRICS = {
    "connectivity_rate": "Connectivity",
    "boundary_validity_rate": "Boundary validity",
    "mean_feature_accuracy": "Feature accuracy",
    "exact_match_rate": "Exact match",
}

FEATURE_METRICS = {
    "room_count_accuracy": "Room count",
    "floor_coverage_accuracy": "Floor coverage",
    "room_size_accuracy": "Room size",
    "aspect_ratio_accuracy": "Aspect ratio",
    "room_size_variation_accuracy": "Size variation",
}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_figure(
    fig: Figure,
    output: Path,
) -> None:

    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved figure: {output}")


def plot_loss(
    path: Path,
    output: Path,
) -> None:

    rows = read_csv(path)

    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [float(r["train_loss"]) for r in rows]
    val_loss = [float(r["val_loss"]) for r in rows]

    best_index = int(np.argmin(val_loss))
    best_epoch = epochs[best_index]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        train_loss,
        label="Training loss",
    )

    ax.plot(
        epochs,
        val_loss,
        label="Validation loss",
    )

    ax.axvline(
        best_epoch,
        linestyle="--",
        color="gray",
        label=f"Best epoch ({best_epoch})",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training and Validation Loss")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, output)


def plot_confusion_matrix(
    path: Path,
    output: Path,
) -> None:

    with open(path, encoding="utf-8") as file:
        rows = list(csv.reader(file))

    generated_counts = rows[0][1:]
    requested_counts = [row[0] for row in rows[1:]]

    matrix = np.array([
        [int(value) for value in row[1:]]
        for row in rows[1:]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(
        range(len(generated_counts)),
        labels=generated_counts,
    )

    ax.set_yticks(
        range(len(requested_counts)),
        labels=requested_counts,
    )

    ax.set_xlabel("Generated room count")
    ax.set_ylabel("Requested room count")
    ax.set_title("Room Count Confusion Matrix")

    threshold = matrix.max() / 2

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                ),
            )

    fig.colorbar(image, ax=ax, label="Samples")

    save_figure(fig, output)


def plot_dungeons(
    path: Path,
    output: Path,
    count: int = 9,
    seed: int = 42,
) -> None:

    rows = read_csv(path)

    if not rows or count <= 0:
        raise ValueError("No dungeons to visualize.")

    rng = np.random.default_rng(seed)

    count = min(count, len(rows))

    indices = rng.choice(
        len(rows),
        size=count,
        replace=False,
    )

    columns = 3
    num_rows = (count + columns - 1) // columns

    fig, axes = plt.subplots(
        num_rows,
        columns,
        figsize=(4 * columns, 5 * num_rows),
        squeeze=False,
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, index in zip(axes.flat, indices):
        row = rows[index]
        size = int(row["size"])

        grid = np.frombuffer(
            bytes.fromhex(row["layout"]),
            dtype=np.uint8,
        ).reshape(size, size)

        ax.imshow(
            grid,
            cmap="gray",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        ax.set_axis_on()

        ax.set_xticks(
            np.arange(-0.5, size, 1),
            minor=True,
        )

        ax.set_yticks(
            np.arange(-0.5, size, 1),
            minor=True,
        )

        ax.grid(
            which="minor",
            color="gray",
            linewidth=0.4,
            alpha=0.35,
        )

        ax.tick_params(
            which="both",
            bottom=False,
            left=False,
            labelbottom=False,
            labelleft=False,
        )

        for spine in ax.spines.values():
            spine.set_visible(False)

        requested = row["requested_room_count"]
        generated = row["room_count"]
        accuracy = float(row["feature_accuracy"])

        description = fill(row["description"], width=45)

        ax.set_title(
            f"Requested: {description}\n"
            f"Rooms: {requested} requested, {generated} generated\n"
            f"Feature accuracy: {accuracy:.0%}",
            fontsize=9,
            pad=10,
        )

    fig.suptitle("Generated Dungeon Samples")
    fig.tight_layout()

    save_figure(fig, output)


def plot_metric_comparison(
    summaries: list[dict],
    labels: list[str],
    metrics: dict[str, str],
    title: str,
    output: Path,
) -> None:

    fig, ax = plt.subplots(figsize=(10, 5))

    positions = np.arange(len(metrics))
    bar_width = 0.8 / len(summaries)

    for i, (summary, label) in enumerate(
        zip(summaries, labels)
    ):
        values = [
            float(summary[key]) * 100
            if summary.get(key) not in (None, "")
            else np.nan
            for key in metrics
        ]

        offset = (
            i - (len(summaries) - 1) / 2
        ) * bar_width

        bars = ax.bar(
            positions + offset,
            values,
            width=bar_width,
            label=label,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.1f}" if np.isfinite(value) else ""
                for value in values
            ],
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(
        positions,
        labels=list(metrics.values()),
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 115)
    ax.set_title(title)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(len(labels), 3),
    )

    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(fig, output)


def plot_comparison(
    paths: list[Path],
    labels: list[str],
    output: Path,
) -> None:

    if not paths:
        raise ValueError("No summaries provided.")

    if len(paths) != len(labels):
        raise ValueError(
            "Each summary must have a corresponding label."
        )

    summaries = []

    for path in paths:
        rows = read_csv(path)

        if len(rows) != 1:
            raise ValueError(
                f"Expected one summary row in {path}."
            )

        summaries.append(rows[0])

    plot_metric_comparison(
        summaries=summaries,
        labels=labels,
        metrics=OVERALL_METRICS,
        title="Overall Model Performance",
        output=output / "overall_comparison.png",
    )

    plot_metric_comparison(
        summaries=summaries,
        labels=labels,
        metrics=FEATURE_METRICS,
        title="Description Feature Accuracy",
        output=output / "feature_comparison.png",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("mode", choices=["loss", "confusion", "dungeons", "compare"])
    parser.add_argument("--input", type=Path, nargs="+", required=True,)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels", nargs="+", default=None)

    args = parser.parse_args()

    output = args.output

    if args.mode == "compare":

        if output is None:
            output = DEFAULT_FIGURES_PATH / "comparison"

        labels = args.labels

        if labels is None:
            labels = [
                path.parent.name for path in args.input
            ]

        plot_comparison(
            paths=args.input,
            labels=labels,
            output=output,
        )

        return

    if len(args.input) != 1:
        parser.error(
            f"{args.mode} requires exactly one input file."
        )

    input_path = args.input[0]

    if output is None:
        output = DEFAULT_FIGURES_PATH / f"{args.mode}.png"

    if args.mode == "loss":
        plot_loss(input_path, output)

    elif args.mode == "confusion":
        plot_confusion_matrix(input_path, output)

    elif args.mode == "dungeons":
        plot_dungeons(
            input_path,
            output,
            count=args.count,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()