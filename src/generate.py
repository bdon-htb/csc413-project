import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import DungeonTransformer
from dungeon import Dungeon

from dungeon_tokenizer import (
    get_special_token_id,
    decode_dungeon,
    BOS_TOKEN,
    SIZE_16_TOKEN,
    SIZE_32_TOKEN,
    START_MAP_TOKEN,
    MAP_END_TOKEN,
    WALL_TOKEN,
    FLOOR_TOKEN,
)


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> DungeonTransformer:

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = DungeonTransformer(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


@torch.no_grad()
def generate_dungeon(
    model: DungeonTransformer,
    tokenizer: Tokenizer,
    description: str,
    size: int,
    device: torch.device,
    temperature: float = 1.0,
) -> Dungeon:

    if temperature < 0:
        raise ValueError("Temperature cannot be negative.")

    if size == 16:
        size_token = SIZE_16_TOKEN
    elif size == 32:
        size_token = SIZE_32_TOKEN
    else:
        raise ValueError("Invalid dungeon size.")

    # Construct the initial prompt.
    tokens = [
        get_special_token_id(tokenizer, BOS_TOKEN)
    ]

    tokens.extend(tokenizer.encode(description).ids)

    tokens.append(
        get_special_token_id(tokenizer, size_token)
    )

    tokens.append(
        get_special_token_id(tokenizer, START_MAP_TOKEN)
    )

    wall_id = get_special_token_id(tokenizer, WALL_TOKEN)
    floor_id = get_special_token_id(tokenizer, FLOOR_TOKEN)
    end_id = get_special_token_id(tokenizer, MAP_END_TOKEN)

    # Only wall and floor tokens are valid map tiles.
    tile_ids = [wall_id, floor_id]

    # Autoregressive generation.
    for _ in range(size * size):
        x = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=device,
        )

        logits = model(x)

        # Extract the prediction for the next_token.
        next_logits = logits[0, -1, tile_ids]

        if temperature == 0:
            next_index = int(torch.argmax(next_logits).item())
        else:
            probabilities = torch.softmax(
                next_logits / temperature,
                dim=-1,
            )

            next_index = int(torch.multinomial(
                probabilities,
                num_samples=1,
            ).item())

        next_token = tile_ids[next_index]
        tokens.append(next_token)

    tokens.append(end_id)

    return decode_dungeon(tokenizer, tokens)


def main():
    pretrained_path = Path(__file__).resolve().parent / "pretrained"
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=pretrained_path / "model.pt",
    )

    parser.add_argument(
        "--description",
        type=str,
        required=True,
    )

    parser.add_argument("--tokenizer", type=Path, default=pretrained_path / "tokenizer.json")
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(
        str(args.tokenizer)
    )

    model = load_model(args.checkpoint, device)

    dungeon = generate_dungeon(
        model=model,
        tokenizer=tokenizer,
        description=args.description,
        size=args.size,
        device=device,
        temperature=args.temperature,
    )

    print("Description:", args.description)
    print("Temperature:", args.temperature)
    print()
    print(dungeon)


if __name__ == "__main__":
    main()