"""
Column names used in the dungeon dataset.
"""

# Procedural generation algorithm used to create the dungeon.
ALGORITHM = "algorithm"

# Random seed used for reproducible dungeon generation.
SEED = "seed"

# Dungeon dimensions in tiles.
WIDTH = "width"
HEIGHT = "height"

# Number of rooms generated in the dungeon.
ROOM_COUNT = "room_count"

# Natural-language description used to condition the model.
DESCRIPTION = "description"

# Relative filesystem path to the saved dungeon grid.
MAP_FILE_PATH = "map_file_path"

# Proportion of dungeon tiles that are traversable floor (0.0 to 1.0).
FLOOR_RATIO = "floor_ratio"

FIELD_NAMES = [
    ALGORITHM,
    SEED,
    WIDTH,
    HEIGHT,
    ROOM_COUNT,
    DESCRIPTION,
    MAP_FILE_PATH,
    FLOOR_RATIO
]