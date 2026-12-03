import random
from pathlib import Path

import gradio as gr
from matplotlib.figure import Figure
import numpy as np
import torch
from tokenizers import Tokenizer

from generate import load_model, generate_dungeon
from description import create_description
from evaluate import evaluate_description
import dungeon_analysis as da

from basic_bsp import basic_bsp

PRETRAINED_PATH = Path(__file__).resolve().parent / "pretrained"
CHECKPOINT_PATH = PRETRAINED_PATH / "model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = Tokenizer.from_file(str(PRETRAINED_PATH / "tokenizer.json"))
model = load_model(CHECKPOINT_PATH, device)


def visualize_dungeon(dungeon):
    fig = Figure(figsize=(5, 5))
    ax = fig.subplots()

    ax.imshow(
        dungeon.grid,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    ax.set_xticks(
        np.arange(-0.5, dungeon.width, 1),
        minor=True
    )
    ax.set_yticks(
        np.arange(-0.5, dungeon.height, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="gray",
        linewidth=0.5,
        alpha=0.25
    )

    ax.tick_params(
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False
    )

    fig.tight_layout()
    return fig


def generate(description, temperature, seed, randomize_seed):
    description = ", ".join(part.strip().lower() for part in description.split(","))
    features = description.split(", ")
    choices = [
        ("1 room", "2 rooms", "3 rooms", "4 rooms"),
        ("low floor coverage", "moderate floor coverage", "high floor coverage"),
        ("small rooms", "medium rooms", "large rooms"),
        ("square rooms", "moderately elongated rooms", "elongated rooms"),
        ("uniform room sizes", "varied room sizes"),
    ]
    if (len(features) not in (4, 5)
            or any(feature not in allowed for feature, allowed in zip(features, choices))
            or len(features) != (4 if features[0] == "1 room" else 5)):
        raise gr.Error(
            "Use the structured format shown in the example, or click Random Description. "
            "Include size variation only when requesting multiple rooms."
        )

    if randomize_seed:
        seed = random.randint(0, 2**32 - 1)

    seed = int(seed)
    torch.manual_seed(seed)

    dungeon = generate_dungeon(
        model=model,
        tokenizer=tokenizer,
        description=description,
        size=16,
        device=device,
        temperature=temperature
    )

    actual_description = create_description(dungeon)
    adherence = evaluate_description(dungeon, description)
    accuracy = sum(adherence.values()) / len(adherence)

    metrics = {
        "Feature accuracy": f"{accuracy:.1%}",
        "Room count": len(da.detect_rooms(dungeon)),
        "Floor coverage": f"{da.floor_ratio(dungeon):.1%}",
        "Connected": da.is_connected(dungeon),
        "Valid boundary": da.has_valid_boundary(dungeon)
    }

    return visualize_dungeon(dungeon), actual_description, metrics, seed


def random_description():
    dungeon = basic_bsp(
        width=16,
        height=16,
        seed=random.randint(0, 2**32 - 1),
        target_room_count=random.randint(1, 4)
    )

    return create_description(dungeon)


with gr.Blocks() as demo:
    gr.Markdown("# Text-to-Dungeon Generator")
    gr.Markdown(
        "Generate a 16×16 dungeon using a trained "
        "decoder-only Transformer."
    )

    with gr.Row():
        with gr.Column():
            description = gr.Textbox(
                label="Dungeon description",
                value=(
                    "3 rooms, moderate floor coverage, "
                    "medium rooms, square rooms, uniform room sizes"
                ),
                lines=4
            )

            random_description_button = gr.Button(
                "Random Description"
            )

            temperature = gr.Slider(
                minimum=0.0,
                maximum=2.0,
                value=1.0,
                step=0.1,
                label="Temperature"
            )

            seed = gr.Number(
                value=42,
                precision=0,
                label="Random seed"
            )

            generate_button = gr.Button(
                "Generate Dungeon",
                variant="primary"
            )

            randomize_seed = gr.Checkbox(
                label="Randomize seed",
                value=True
            )

        with gr.Column():
            dungeon_plot = gr.Plot(label="Generated dungeon")

            actual_description = gr.Textbox(
                label="Actual description",
                interactive=False
            )

            metrics = gr.JSON(label="Evaluation metrics")

    generate_button.click(
        fn=generate,
        inputs=[description, temperature, seed, randomize_seed],
        outputs=[dungeon_plot, actual_description, metrics, seed]
    )

    random_description_button.click(
        fn=random_description,
        inputs=[],
        outputs=[description]
    )


if __name__ == "__main__":
    demo.launch(show_error=True)