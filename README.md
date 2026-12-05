# Text-to-Dungeon Generation Using Transformers

CSC413 — Neural Networks and Deep Learning, Fall 2026

This project investigates whether a decoder-only Transformer trained from scratch can generate coherent 16×16 binary dungeon layouts conditioned on structured textual descriptions. The model learns from synthetic layouts produced using binary space partitioning (BSP) and autoregressively generates wall and floor tiles. It is trained on consumer-grade hardware without pretrained language-model weights.

## Model

![Decoder-only Transformer architecture and autoregressive dungeon generation pipeline](src/figures/readme/model_architecture.png)

A byte pair encoding (BPE) tokenizer encodes the text. The model receives `[BOS]`, description tokens, `[SIZE_16]`, `[START_MAP]`, and, during training, the ground-truth grid flattened in row-major order followed by `[MAP_END]`. Learned token and absolute positional embeddings are added before four decoder blocks. Each block contains four-head causal self-attention and a position-wise feed-forward network (256 → 1,024 → 256) with Gaussian Error Linear Unit (GELU) activation. Each sublayer is followed by dropout, a residual addition and layer normalization (post-normalization). The output projection maps each position to 97 vocabulary logits. At inference, only wall and floor logits are sampled at each of 256 steps; `[MAP_END]` is appended afterwards. The illustrated dungeon in the architecture figure is a procedural generator example, not a test prediction.

### Parameter count

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Token embedding | 97 × 256 | 24,832 |
| Position embedding | 1,280 × 256 | 327,680 |
| Attention (4 blocks) | 4 × (4 × 256² + 4 × 256) | 1,052,672 |
| Feed-forward networks (4 blocks) | 4 × (256 × 1,024 + 1,024 + 1,024 × 256 + 256) | 2,102,272 |
| Layer normalization (8 layers) | 8 × (256 + 256) | 4,096 |
| Output projection | 256 × 97 + 97 | 24,929 |
| **Total** | | **3,536,481** |

Attention includes the query, key, value and output projections and their biases. The two layer-normalization layers in each block have learned scale and bias. The embedding and output projection weights are not tied. Dropout and GELU have no trainable parameters.

### Examples from the test set

![Two actual held-out references alongside the recorded Transformer outputs: one satisfies all five properties, while the other contains only one of two requested rooms](src/figures/readme/test_examples.png)

Both examples use the selected epoch-33 checkpoint and the recorded temperature-1.0, seed-42 test evaluation. White represents traversable floor and black represents walls. The reference maps were regenerated from the original held-out dataset using the commands below. Exact feature match does not require reproducing the reference map tile for tile.

| | Successful example | Unsuccessful example |
| --- | --- | --- |
| Test result row (1-based, excluding header) | 1 | 70 |
| Requested description | 4 rooms, low floor coverage, small rooms, square rooms, uniform room sizes | 2 rooms, low floor coverage, small rooms, square rooms, uniform room sizes |
| Detected description | 4 rooms, low floor coverage, small rooms, square rooms, uniform room sizes | 1 room, low floor coverage, medium rooms, square rooms |
| Feature accuracy | 5/5 (100%) | 2/5 (40%) |
| Connectivity and boundary validity | Both valid | Both valid |

The unsuccessful output contains one rectangular room and a dead-end corridor rather than two rooms. This illustrates why structural validity alone is insufficient to evaluate description adherence.

## Data

All data are synthetic; no external game assets or personal data are used. The generator adapts [RogueBasin's basic BSP dungeon generation algorithm](https://roguebasin.com/index.php/Basic_BSP_Dungeon_generation) to control room count through capacity-preserving partitions. It generates one to four rectangular rooms, each at least 4×4 tiles, with connecting corridors in a 16×16 binary grid. Requested room count is sampled uniformly before deduplication.

We generated 1,000 layouts (seeds 42–1,041), removed 23 exact duplicates, and stratified the remaining layouts by room count using an approximately 80/10/10 training/validation/test split (seed 42). We then generated 9,000 more layouts (seeds 1,042–10,041), removed 915 duplicates against all existing and previously accepted maps, and added the remaining 8,085 only to training. The original held-out splits remain fixed. No rotations, reflections or other data augmentation were applied; exact deduplication does not remove transformed equivalents.

| Subset | Initial layouts | Expanded layouts |
| --- | ---: | ---: |
| Training | 780 | 8,865 |
| Validation | 96 | 96 |
| Test | 101 | 101 |
| Total | 977 | 9,062 |

### Summary statistics

| Room count | Initial training | Expanded training | Validation | Test |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 184 | 1,513 | 23 | 23 |
| 2 | 190 | 2,436 | 23 | 25 |
| 3 | 204 | 2,474 | 25 | 27 |
| 4 | 202 | 2,442 | 25 | 26 |
| Mean floor coverage | 38.51% | 37.63% | 38.06% | 36.62% |
| Distinct structured descriptions | 67 | 88 | 45 | 49 |

The initial 1,000 layouts (before deduplication) have mean floor coverage 38.54%, mean per-layout room area 47.25 tiles and mean per-layout room aspect ratio 1.60. Room-count detection correctly identifies all 1,000 generator room counts, although the detector can fail on irregular generated rooms or wide corridors.

Descriptions are derived from geometry rather than generator metadata. A 3×3 morphological erosion removes narrow corridors, four-connected breadth-first search (BFS) finds components, and each bounding box is expanded by one tile on each side to estimate the original room. Room count, floor coverage, mean area, mean longer-to-shorter side ratio, and room-area coefficient of variation are converted into structured descriptions. The variation feature is omitted for single-room layouts.

| Property | Category thresholds |
| --- | --- |
| Floor coverage | Low < 0.35; moderate 0.35–<0.43; high ≥ 0.43 |
| Mean room area | Small < 28; medium 28–<45; large ≥ 45 tiles |
| Mean aspect ratio | Square < 1.33; moderately elongated 1.33–<1.67; elongated ≥ 1.67 |
| Room-area coefficient of variation | Uniform < 0.25; varied ≥ 0.25 |

The thresholds were chosen using the initial dataset before splitting; the three-way thresholds approximate its 33rd and 67th percentiles. The BPE tokenizer is trained on initial training descriptions only (target vocabulary 256, minimum merge frequency 2, actual vocabulary 97 including special tokens). Text and row-major tile tokens are combined, right-padded within batches, and shifted by one position for next-token prediction.

## Training and hyperparameter selection

![Training and validation cross-entropy over 100 epochs on the expanded dataset; lowest validation loss occurs at epoch 33](src/figures/readme/training_curve.png)

Training uses teacher forcing, categorical cross-entropy (only the 256 tile targets and `[MAP_END]` contribute), AdamW, learning rate 0.0003, weight decay 0.01, batch size 8, dropout 0.1, gradient clipping at norm 1.0, and seed 42. The model has four decoder blocks, four heads, 256-dimensional embeddings, 1,024-dimensional feed-forward hidden layers, and a maximum context of 1,280 tokens. All models were trained locally on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB dedicated memory).

| Training samples | Epoch budget | Best epoch | Minimum validation loss | Validation connectivity | Mean feature accuracy | Exact match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 780 | 20 | 20 | 0.0762 | 70.8% | 56.8% | 11.5% |
| 780 | 100 | 28 | 0.0730 | 66.7% | 63.2% | 17.7% |
| 8,865 | 20 | 19 | 0.0536 | 95.8% | 77.7% | 31.3% |
| 8,865 | 100 | 33 | 0.0507 | 96.9% | 82.9% | 44.8% |

The expanded 100-epoch run has the lowest validation loss, with its best checkpoint at epoch 33. Both extended runs overfit after their best epochs. Dataset size and epoch budget were varied while the other training hyperparameters were fixed; no systematic architecture or learning-rate search was conducted. Dataset size also changes the number of optimizer updates per epoch.

Sampling temperature was compared on the validation set using the selected checkpoint:

| Temperature | Mean feature accuracy | Exact match | Diversity |
| ---: | ---: | ---: | ---: |
| 0 (greedy) | 69.1% | 26.0% | 46.9% |
| 0.5 | 79.3% | 39.6% | 99.0% |
| 0.75 | 80.9% | 41.7% | 100% |
| 1.0 | 82.9% | 44.8% | 100% |
| 1.25 | 78.1% | 41.7% | 100% |

Temperature 1.0 provides the highest recorded mean feature and exact match accuracies in this comparison while preserving exact-layout diversity; it is used for the final test evaluation. These are single-seed measurements, not estimates of statistical uncertainty.

## Results

Structural validity is measured by connectivity (one nonempty four-connected floor component) and boundary validity (all perimeter tiles are walls). Description adherence is measured by per-feature accuracy, mean per-layout fraction of requested features matched, exact match (all requested features matched), and room-count mean absolute error (MAE). Diversity is the fraction of exact unique layouts; conditional diversity averages that fraction over repeated prompt groups, excluding singletons. Room-size variation accuracy is computed only for prompts requesting it.

The comparison uses one generated layout per test entry, at temperature 1.0 for the Transformer and seed 42 for all methods. Unconditional BSP samples a random room count; conditioned BSP uses the requested room count but does not explicitly target the other four properties.

| Metric (101 test layouts) | Random BSP | Conditioned BSP | Transformer |
| --- | ---: | ---: | ---: |
| Connectivity | 100% | 100% | 100% |
| Boundary validity | 100% | 100% | 100% |
| Room count MAE | 1.1485 | 0.0000 | 0.0495 |
| Room count accuracy | 23.8% | 100% | 95.0% |
| Floor coverage accuracy | 39.6% | 50.5% | 79.2% |
| Room area accuracy | 32.7% | 64.4% | 85.1% |
| Aspect ratio accuracy | 38.6% | 50.5% | 67.3% |
| Room size variation accuracy | 39.7% | 59.0% | 75.6% |
| Mean feature accuracy | 34.9% | 65.1% | 80.9% |
| Exact match | 1.0% | 11.9% | 40.6% |
| Diversity | 100% | 100% | 100% |
| Conditional diversity | 100% | 100% | 100% |

The model performs reasonably for this task: every test output is connected and has an intact boundary without explicitly enforcing either property, 96/101 outputs match the requested room count, and the five room-count errors differ by only one room. It matches all requested features in 41/101 cases. On validation, shuffling complete conditioning descriptions and evaluating against the original descriptions reduces mean feature accuracy from 82.9% to 32.1% and exact match from 44.8% to 1.0%. This provides evidence that the model uses the conditioning text rather than simply learning the overall distribution of BSP layouts.

The model outperforms both baselines in overall description adherence, although the conditioned baseline guarantees room count by construction and neither BSP baseline is optimized to satisfy all five features. BSP also guarantees structural validity and is much faster in the recorded implementations (about 0.6 seconds for 101 layouts versus 80.3 seconds for the Transformer). These timings are not a controlled performance benchmark. Aspect ratio remains comparatively difficult to match. The model can also produce wider corridors or irregular rooms that confuse the erosion-based detector.

## Limitations and ethical considerations

The model is trained only on 16×16 BSP layouts and fixed-format descriptions. It does not establish unrestricted natural-language generation, generalization to other dungeon algorithms or sizes, or novelty relative to training layouts. Single-seed experiments and unmatched optimizer-update budgets limit the interpretation of training comparisons. The initial dataset was used to set feature thresholds before splitting, and the initial model was preliminarily evaluated on the test split; the subsequent comparisons and checkpoint selection used validation.

Although the synthetic dataset avoids collection of personal information and copying existing game assets, the system could be used to automatically publish levels without human review. Invalid, misleadingly labelled or unenjoyable layouts could undermine the player experience or be unsuitable for accessibility needs. Generated levels should therefore be checked and playtested before release rather than treated as a substitute for human level design. Training and inference are feasible on consumer hardware, but energy consumption and environmental impact were not measured.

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

## Author contributions

This project was completed individually by Brandon Phillips,
who was responsible for all aspects of the project, including
dataset generation and preprocessing, model implementation,
training, experimental design, evaluation, and documentation.

## AI disclosure

ChatGPT (OpenAI) was used for background research, locating relevant resources, explaining concepts, assisting with debugging, suggesting code and experimental procedures, and helping organize the repository and its run instructions.
