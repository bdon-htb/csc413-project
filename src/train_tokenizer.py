import csv
from pathlib import Path

import dataset_schema as schema
from cfg import DEFAULT_DATA_PATH, DEFAULT_SPLITS_PATH
from dungeon_tokenizer import train_tokenizer, SPECIAL_TOKENS


def load_descriptions(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return [row[schema.DESCRIPTION] for row in reader]


def main():
    descriptions = load_descriptions(
        DEFAULT_SPLITS_PATH / "train.csv"
    )

    tokenizer = train_tokenizer(descriptions)
    tokenizer.save(str(DEFAULT_DATA_PATH / "tokenizer.json"))

    print("Vocabulary size:", tokenizer.get_vocab_size())

    encoding = tokenizer.encode(
        "2 rooms, low floor coverage, medium rooms"
    )

    print("Tokens:", encoding.tokens)
    print("Token IDs:", encoding.ids)

    for token in SPECIAL_TOKENS:
        print(token, tokenizer.token_to_id(token))


if __name__ == "__main__":
    main()