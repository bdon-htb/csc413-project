import numpy as np

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

import dataset_schema as schema
from dungeon import Dungeon, WALL, FLOOR

PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[BOS]"
SIZE_16_TOKEN = "[SIZE_16]"
SIZE_32_TOKEN = "[SIZE_32]"
START_MAP_TOKEN = "[START_MAP]"
MAP_END_TOKEN = "[MAP_END]"
WALL_TOKEN = "[WALL]"
FLOOR_TOKEN = "[FLOOR]"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    SIZE_16_TOKEN,
    SIZE_32_TOKEN,
    START_MAP_TOKEN,
    MAP_END_TOKEN,
    WALL_TOKEN,
    FLOOR_TOKEN,
]

VOCAB_SIZE = 256
MIN_FREQUENCY = 2


def train_tokenizer(descriptions: list[str]) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = Whitespace() # pyright: ignore[reportAttributeAccessIssue]

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE, # pyright: ignore[reportCallIssue]
        min_frequency=MIN_FREQUENCY, # pyright: ignore[reportCallIssue]
        special_tokens=SPECIAL_TOKENS, # pyright: ignore[reportCallIssue]
    )

    tokenizer.train_from_iterator(descriptions, trainer=trainer)
    
    return tokenizer


def get_special_token_id(tokenizer: Tokenizer, token: str) -> int:
    token_id = tokenizer.token_to_id(token)

    if token_id is None:
        raise ValueError(f"Unknown token: {token}")

    return token_id


def encode_dungeon(tokenizer: Tokenizer, dungeon: Dungeon) -> list[int]:
    tokens = [get_special_token_id(tokenizer, BOS_TOKEN)]

    description = dungeon.metadata[schema.DESCRIPTION]
    description_tokens = tokenizer.encode(description).ids

    tokens.extend(description_tokens)

    if dungeon.width != dungeon.height:
        raise ValueError("Dungeon must be square.")

    if dungeon.width == 16:
        tokens.append(get_special_token_id(tokenizer, SIZE_16_TOKEN))
    elif dungeon.width == 32:
        tokens.append(get_special_token_id(tokenizer, SIZE_32_TOKEN))
    else:
        raise ValueError(f"{dungeon.width} is an invalid dungeon size.")

    tokens.append(get_special_token_id(tokenizer, START_MAP_TOKEN))

    wall_id = get_special_token_id(tokenizer, WALL_TOKEN)
    floor_id = get_special_token_id(tokenizer, FLOOR_TOKEN)

    map_tokens = [
        floor_id if tile == FLOOR else wall_id
        for tile in dungeon.grid.flatten()
    ]

    tokens.extend(map_tokens)
    tokens.append(get_special_token_id(tokenizer, MAP_END_TOKEN))

    return tokens


def decode_dungeon(tokenizer: Tokenizer, tokens: list[int]) -> Dungeon:
    size_16_id = get_special_token_id(tokenizer, SIZE_16_TOKEN)
    size_32_id = get_special_token_id(tokenizer, SIZE_32_TOKEN)
    start_id = get_special_token_id(tokenizer, START_MAP_TOKEN)
    end_id = get_special_token_id(tokenizer, MAP_END_TOKEN)

    start_index = tokens.index(start_id)
    end_index = tokens.index(end_id, start_index + 1)

    size_id = tokens[start_index - 1]

    if size_id == size_16_id:
        size = 16
    elif size_id == size_32_id:
        size = 32
    else:
        raise ValueError("Invalid dungeon size token.")

    map_tokens = tokens[start_index + 1:end_index]

    if len(map_tokens) != size * size:
        raise ValueError("Incorrect number of map tokens.")

    wall_id = get_special_token_id(tokenizer, WALL_TOKEN)
    floor_id = get_special_token_id(tokenizer, FLOOR_TOKEN)

    tiles = []

    for token in map_tokens:
        if token == wall_id:
            tiles.append(WALL)
        elif token == floor_id:
            tiles.append(FLOOR)
        else:
            raise ValueError(f"Invalid tile token: {token}")

    grid = np.array(tiles, dtype=np.uint8).reshape(size, size)

    description_tokens = tokens[1:start_index - 1]
    description = tokenizer.decode(description_tokens)

    return Dungeon(
        grid=grid,
        metadata={
            schema.DESCRIPTION: description,
            schema.WIDTH: size,
            schema.HEIGHT: size,
        },
    )


if __name__ == "__main__":
    from basic_bsp import basic_bsp
    from description import create_description
    from cfg import DEFAULT_DATA_PATH

    tokenizer = Tokenizer.from_file(
        str(DEFAULT_DATA_PATH / "tokenizer.json")
    )

    dungeon = basic_bsp(
        width=16,
        height=16,
        seed=42,
        target_room_count=3,
    )

    dungeon.metadata[schema.DESCRIPTION] = create_description(dungeon)

    tokens = encode_dungeon(tokenizer, dungeon)
    decoded = decode_dungeon(tokenizer, tokens)

    print("Original dungeon:")
    print(dungeon)

    print("\nDecoded dungeon:")
    print(decoded)

    print("\nOriginal description:")
    print(dungeon.metadata[schema.DESCRIPTION])

    print("\nDecoded description:")
    print(decoded.metadata[schema.DESCRIPTION])

    print("\nSequence length:", len(tokens))

    assert np.array_equal(dungeon.grid, decoded.grid)
    assert dungeon.width == decoded.width
    assert dungeon.height == decoded.height

    print("\nRound-trip test passed.")