import argparse
import csv
import time

from pathlib import Path
from functools import partial

from tokenizers import Tokenizer

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer

from model import DungeonTransformer
from dungeon_dataset import DungeonDataset, collate_fn, IGNORE_INDEX
from dungeon_tokenizer import (
    get_special_token_id,
    PAD_TOKEN,
    START_MAP_TOKEN,
)

from cfg import (
    DEFAULT_DATA_PATH,
    MAX_SEQUENCE_LENGTH,
)


def train_epoch(
    model: DungeonTransformer,
    loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> float:

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        # Forward pass.
        logits = model(x)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )

        # Backpropagation.
        loss.backward()

        # Prevent exploding gradients.
        nn.utils.clip_grad_norm_( # pyright: ignore[reportPrivateImportUsage]
            model.parameters(),
            max_norm=1.0,
        )

        # Update parameters.
        optimizer.step()

        # Accumulate loss statistics.
        valid_tokens = (y != IGNORE_INDEX).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / total_tokens


@torch.no_grad()
def validate(
    model: DungeonTransformer,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device
) -> float:

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )

        valid_tokens = (y != IGNORE_INDEX).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / total_tokens


def save_checkpoint(
    path: Path,
    model: DungeonTransformer,
    optimizer: Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    model_config: dict,
) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_config": model_config,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--feedforward-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,)

    args = parser.parse_args()

    data_path = args.data
    splits_path = data_path / "splits"

    torch.manual_seed(args.seed)

    # Select device.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load tokenizer.
    tokenizer = Tokenizer.from_file(
        str(data_path / "tokenizer.json")
    )

    vocab_size = tokenizer.get_vocab_size()

    # Initialize datasets.
    train_dataset = DungeonDataset(
        data_path=data_path,
        split_path=splits_path / "train.csv",
        tokenizer=tokenizer,
    )

    val_dataset = DungeonDataset(
        data_path=data_path,
        split_path=splits_path / "valid.csv",
        tokenizer=tokenizer,
    )

    # Configure batching.
    collate = partial(
        collate_fn,
        pad_id=get_special_token_id(tokenizer, PAD_TOKEN),
        start_map_id=get_special_token_id(tokenizer, START_MAP_TOKEN),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    # Configure model.
    model_config = {
        "vocab_size": vocab_size,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "embedding_dim": args.embedding_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "feedforward_dim": args.feedforward_dim,
        "dropout": args.dropout,
    }

    model = DungeonTransformer(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )

    parameter_count = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Prepare output directory.
    args.output.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    # Training loop.
    with open(
        args.output / "losses.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)
        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "duration",
        ])

        for epoch in range(1, args.epochs + 1):
            start_time = time.perf_counter()

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )

            val_loss = validate(
                model,
                val_loader,
                criterion,
                device,
            )

            duration = time.perf_counter() - start_time

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Train: {train_loss:.4f} | "
                f"Validation: {val_loss:.4f} | "
                f"Time: {duration:.2f}s",
                flush=True,
            )

            # Record training statistics.
            writer.writerow([
                epoch,
                train_loss,
                val_loss,
                duration,
            ])

            file.flush()

            # Save latest checkpoint.
            save_checkpoint(
                args.output / "latest.pt",
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
                model_config,
            )

            # Save best checkpoint.
            if val_loss < best_val_loss:
                best_val_loss = val_loss

                save_checkpoint(
                    args.output / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    train_loss,
                    val_loss,
                    model_config,
                )

                print("Saved best checkpoint.")

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()