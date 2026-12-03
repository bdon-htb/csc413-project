"""
AI disclosure:
ChatGPT (OpenAI) was used for background research, locating relevant
resources, explaining concepts, and assisting with debugging.
"""

from dungeon import Dungeon
import dungeon_analysis as da


# Floor coverage thresholds
FLOOR_RATIO_LOW = 0.35
FLOOR_RATIO_HIGH = 0.43

# Average room area thresholds (in tiles)
ROOM_SIZE_SMALL = 28
ROOM_SIZE_LARGE = 45

# Average room aspect ratio thresholds
ASPECT_RATIO_SQUARE = 1.33
ASPECT_RATIO_ELONGATED = 1.67

# Room size coefficient of variation threshold
ROOM_SIZE_VARIATION = 0.25


def describe_floor_ratio(ratio: float) -> str:
    if ratio < FLOOR_RATIO_LOW:
        return "low floor coverage"
    elif ratio < FLOOR_RATIO_HIGH:
        return "moderate floor coverage"
    else:
        return "high floor coverage"


def describe_average_room_size(size: float) -> str:
    if size < ROOM_SIZE_SMALL:
        return "small rooms"
    elif size < ROOM_SIZE_LARGE:
        return "medium rooms"
    else:
        return "large rooms"


def describe_room_size_variation(variation: float) -> str:
    if variation < ROOM_SIZE_VARIATION:
        return "uniform room sizes"
    else:
        return "varied room sizes"


def describe_room_aspect_ratio(ratio: float) -> str:
    if ratio < ASPECT_RATIO_SQUARE:
        return "square rooms"
    elif ratio < ASPECT_RATIO_ELONGATED:
        return "moderately elongated rooms"
    else:
        return "elongated rooms"


def create_description(dungeon: Dungeon) -> str:
    ratio = da.floor_ratio(dungeon)
    rooms = da.detect_rooms(dungeon)
    room_count = len(rooms)

    room_label = "room" if room_count == 1 else "rooms"

    features = [
        f"{room_count} {room_label}",
        describe_floor_ratio(ratio),
    ]

    if room_count > 0:
        features.append(
            describe_average_room_size(
                da.average_room_size(rooms)
            )
        )

        features.append(
            describe_room_aspect_ratio(
                da.average_room_aspect_ratio(rooms)
            )
        )

    if room_count > 1:
        features.append(
            describe_room_size_variation(
                da.room_size_variation(rooms)
            )
        )

    return ", ".join(features)