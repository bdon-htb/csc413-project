import csv
from pathlib import Path
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer

import dataset_schema as schema
from dungeon import Dungeon
from dungeon_tokenizer import encode_dungeon, get_special_token_id, PAD_TOKEN, START_MAP_TOKEN

from cfg import MAX_SEQUENCE_LENGTH

IGNORE_INDEX = -100


class DungeonDataset(Dataset):
    def __init__(
        self,
        data_path: Path,
        split_path: Path,
        tokenizer: Tokenizer,
    ):
        self.data_path = data_path
        self.tokenizer = tokenizer

        with open(split_path, encoding="utf-8") as file:
            self.samples = list(csv.DictReader(file))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self.samples[index]

        grid = np.load(
            self.data_path / row[schema.MAP_FILE_PATH]
        )

        dungeon = Dungeon(grid=grid, metadata=row)
        tokens = encode_dungeon(self.tokenizer, dungeon)

        return torch.tensor(tokens, dtype=torch.long)


def collate_fn(
    samples: list[torch.Tensor],
    pad_id: int,
    start_map_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Pad sequences to equal lengths.
    batch = pad_sequence(
        samples,
        batch_first=True,
        padding_value=pad_id,
    )

    # Construct input and target tensors.
    x = batch[:, :-1]
    y = batch[:, 1:].clone()

    # Mask padding tokens.
    y[y == pad_id] = IGNORE_INDEX

    # Mask description and prefix tokens.
    for i, sample in enumerate(samples):
        start_index = (sample == start_map_id).nonzero()[0].item()
        y[i, :start_index] = IGNORE_INDEX

    return x, y


if __name__ == "__main__":
    from cfg import DEFAULT_DATA_PATH, DEFAULT_SPLITS_PATH
    from dungeon_tokenizer import decode_dungeon

    tokenizer = Tokenizer.from_file(
        str(DEFAULT_DATA_PATH / "tokenizer.json")
    )

    dataset = DungeonDataset(
        data_path=DEFAULT_DATA_PATH,
        split_path=DEFAULT_SPLITS_PATH / "train.csv",
        tokenizer=tokenizer,
    )

    print("Dataset size:", len(dataset))

    sample = dataset[0]

    print("Tensor shape:", sample.shape)
    print("Tensor dtype:", sample.dtype)
    print("Sequence length:", len(sample))
    print("Token IDs:", sample.tolist())

    assert sample.dtype == torch.long
    assert sample.ndim == 1

    decoded = decode_dungeon(tokenizer, sample.tolist())

    print("\nDecoded description:")
    print(decoded.metadata[schema.DESCRIPTION])

    print("\nDecoded dungeon:")
    print(decoded)

    original_grid = np.load(
        DEFAULT_DATA_PATH / dataset.samples[0][schema.MAP_FILE_PATH]
    )

    assert np.array_equal(original_grid, decoded.grid)

    for sample in dataset:
        assert sample.dtype == torch.long
        assert sample.ndim == 1
        assert len(sample) <= MAX_SEQUENCE_LENGTH
        assert sample.min().item() >= 0
        assert sample.max().item() < tokenizer.get_vocab_size()

    print("All training samples passed validation.")

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=partial(
            collate_fn,
            pad_id=get_special_token_id(tokenizer, PAD_TOKEN),
            start_map_id=get_special_token_id(tokenizer, START_MAP_TOKEN),
        ),
    )

    x, y = next(iter(loader))

    print("\nBatch input shape:", x.shape)
    print("Batch target shape:", y.shape)

    assert x.shape == y.shape
    assert x.shape[0] == 8
    assert x.dtype == torch.long
    assert y.dtype == torch.long

    print("\nFirst sample input:")
    print(x[0].tolist())

    print("\nFirst sample target:")
    print(y[0].tolist())

    # Each 16x16 dungeon should have 256 tile targets
    # and one MAP_END target.
    valid_targets = (y != IGNORE_INDEX).sum(dim=1)

    print("\nUnmasked targets per sample:")
    print(valid_targets.tolist())

    assert torch.all(valid_targets == 257)

    print("\nBatch test passed.")

    print("\nDataset test passed.")