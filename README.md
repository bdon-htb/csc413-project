# Text-to-Dungeon Generation Using Transformers

For CSC413 — Neural Networks and Deep Learning, Fall 2026

This project trains a decoder-only Transformer from scratch to generate 16×16 binary dungeon layouts conditioned on structured text descriptions. Training layouts are produced by binary space partitioning (BSP). The model generates wall and floor tokens autoregressively.

## Quick start (no training required)

The selected pretrained model and its original BPE tokenizer are included in `src/pretrained/`. Python 3.10 is recommended. Run the following from the repository root in Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/demo.py
```

On macOS/Linux, use `source .venv/bin/activate` instead of the Windows activation command. Open the local URL printed by Gradio (normally http://127.0.0.1:7860).

The demo automatically uses CUDA if available, otherwise CPU. No API key, generated dataset, or retraining is required. CPU inference may take longer. For GPU training, install the appropriate CUDA-enabled PyTorch build using the [official installation selector](https://pytorch.org/get-started/locally/). On a CPU-only machine, installing the CPU PyTorch build before the remaining requirements can avoid unnecessary CUDA dependencies.

Click **Random Description** for a feasible structured prompt, and **Generate Dungeon** to sample a layout. Enable **Randomize seed** to obtain different samples from the same prompt (temperature must be greater than zero). Disable it to reuse the displayed seed.

### Command-line inference

From the repository root:

```bat
python src/generate.py --description "3 rooms, moderate floor coverage, medium rooms, square rooms, uniform room sizes" --size 16 --temperature 1.0 --seed 42
```

The CLI uses the included model and tokenizer by default. Use `--checkpoint` and `--tokenizer` together to select another compatible pair. Although the source includes a 32×32 size token, the supplied model is trained only on 16×16 layouts.

### Prompt format

Use comma-separated features in this order:

| Feature | Supported values |
| --- | --- |
| Room count | `1 room`, `2 rooms`, `3 rooms`, `4 rooms` |
| Floor coverage | `low floor coverage`, `moderate floor coverage`, `high floor coverage` |
| Room size | `small rooms`, `medium rooms`, `large rooms` |
| Aspect ratio | `square rooms`, `moderately elongated rooms`, `elongated rooms` |
| Room size variation | `uniform room sizes`, `varied room sizes` (omit for a single room) |

Not every combination is geometrically feasible. Random Description samples a BSP layout and extracts its properties to avoid infeasible prompts. Free-form natural language is not supported by the trained model.

## Repository layout

```text
requirements.txt
src/
  pretrained/          # Selected checkpoint and original tokenizer
  basic_bsp.py         # Procedural generator
  dungeon.py           # Dungeon and room representations
  dungeon_analysis.py  # Geometry and structural metrics
  description.py       # Structured feature labels
  generate_dataset.py  # Generate maps and metadata
  preprocess_dataset.py # Deduplicate and split
  expand_dataset.py    # Expand training data, preserve held-out splits
  dungeon_tokenizer.py # BPE and map token encoding/decoding
  train_tokenizer.py   # Train tokenizer from original training descriptions
  dungeon_dataset.py   # PyTorch dataset and batching
  model.py             # Decoder-only Transformer
  train.py             # Training and checkpoints
  generate.py          # CLI inference
  evaluate.py          # Transformer evaluation and shuffled conditioning
  evaluate_procedural.py # Random and room-count-conditioned BSP
  visualize.py         # Loss, confusion, dungeon and comparison plots
  demo.py              # Gradio interface
  test_*.py            # Dataset analysis checks
  checkpoints/         # Recorded training loss CSVs
  evaluation/          # Recorded experiment CSVs
  figures/             # Recorded figures
```

## Reproduce the dataset

The large generated datasets and intermediate model checkpoints are not included. All commands in the remaining sections are run from `src/`:

```bat
cd src
python generate_dataset.py --algorithm basic_bsp --count 1000 --width 16 --height 16 --seed 42 --min-rooms 1 --max-rooms 4 --min-room-size 4 --output data
python preprocess_dataset.py --data data --output data/splits --seed 42
python -c "import shutil; shutil.copyfile('pretrained/tokenizer.json', 'data/tokenizer.json')"
python generate_dataset.py --algorithm basic_bsp --count 9000 --width 16 --height 16 --seed 1042 --min-rooms 1 --max-rooms 4 --min-room-size 4 --output data_additional
python expand_dataset.py --original data --additional data_additional --output data_expanded
```

`data_expanded` must not already exist when running the expansion script. Use a fresh working directory or move the existing generated dataset before repeating the process. The original split contains 780 training, 96 validation and 101 test layouts; expansion increases training to 8,865 while preserving the validation and test sets. Exact duplicate layouts are excluded. The supplied tokenizer is copied to reproduce the original token IDs; to train a new tokenizer instead, run `python train_tokenizer.py` after preprocessing and before expansion. Do not use a newly trained tokenizer with the supplied checkpoint unless its mappings and encoding match.

Optional dataset checks:

```bat
python test_room_detection.py
python test_descriptions.py
```

## Train the models

The default architecture has 4 Transformer blocks, 4 attention heads, embedding dimension 256, feedforward dimension 1024, dropout 0.1, and a maximum sequence length of 1280. The original training used batch size 8, AdamW, learning rate 0.0003 and seed 42.

```bat
python train.py --data data --epochs 20 --output checkpoints/baseline
python train.py --data data --epochs 100 --output checkpoints/extended
python train.py --data data_expanded --epochs 20 --output checkpoints/expanded
python train.py --data data_expanded --epochs 100 --output checkpoints/expanded_extended
```

Training writes `losses.csv`, `best.pt` (minimum validation loss), and `latest.pt`. The provided inference checkpoint is the epoch-33 checkpoint from the last experiment, with optimizer state removed. Re-running training in these directories overwrites the corresponding logs; use distinct output directories if preserving the originals. Exact numerical reproduction across hardware and library versions is not guaranteed.

## Evaluate

After regenerating the datasets, evaluate the supplied model on the test split without training:

```bat
python evaluate.py --data data_expanded --checkpoint pretrained/model.pt --split test --temperature 1.0 --seed 42 --output evaluation/reproduced_final_test
python evaluate_procedural.py --data data_expanded --split test --seed 42 --output evaluation/reproduced_random_test
python evaluate_procedural.py --data data_expanded --split test --seed 42 --conditioned --output evaluation/reproduced_conditioned_test
```

For validation and conditioning ablation:

```bat
python evaluate.py --data data_expanded --checkpoint pretrained/model.pt --split valid --output evaluation/reproduced_valid
python evaluate.py --data data_expanded --checkpoint pretrained/model.pt --split valid --shuffle-descriptions --output evaluation/reproduced_shuffled_valid
```

To reproduce training comparisons, use the appropriate regenerated `best.pt` with the corresponding dataset and `--split valid`. For temperature comparisons, run validation at temperatures 0, 0.5, 0.75, 1.0 and 1.25, with separate output directories.

Each evaluation produces sample-level results, an aggregate summary, and a room-count confusion matrix. Exact match means every requested feature matches the detected geometry, not that the generated map equals a reference map. Diversity is the fraction of distinct generated layouts, not novelty against the training dataset.

## Visualize recorded results

The included CSVs allow plots to be regenerated without training or inference:

```bat
python visualize.py loss --input checkpoints/expanded_extended/losses.csv --output figures/expanded_extended_loss.png
python visualize.py confusion --input evaluation/final_test/room_count_confusion.csv --output figures/test/confusion.png
python visualize.py dungeons --input evaluation/final_test/results.csv --output figures/test/dungeons.png --count 9 --seed 42
python visualize.py compare --input evaluation/procedural_random_test/summary.csv evaluation/procedural_conditioned_test/summary.csv evaluation/final_test/summary.csv --labels "Random BSP" "Room-count-conditioned BSP" "Transformer" --output figures/test
```

The recorded results use 16×16 BSP-style layouts and structured descriptions. The procedural conditioned baseline controls room count only. The experiments use one sampling seed; measured connectivity is not a guarantee of valid generation.

## AI disclosure

ChatGPT (OpenAI) was used for background research, locating relevant resources, explaining concepts, assisting with debugging, suggesting code and experimental procedures, and helping organize the repository and its run instructions.
