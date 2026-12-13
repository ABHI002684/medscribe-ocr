import argparse
import csv
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "train"
DEFAULT_LABEL_FILE = PROJECT_ROOT / "data" / "raw" / "Train_Label.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def load_annotations(label_file: Path) -> list[dict[str, str]]:
    if not label_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {label_file}")

    with label_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        required = {"Images", "Text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain Images and Text columns")

        rows = list(reader)

    if not rows:
        raise ValueError("Training annotation file is empty")

    return rows


def validate_dataset(
    rows: list[dict[str, str]],
    image_dir: Path,
) -> None:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    filenames = set()

    for row in rows:
        filename = row["Images"].strip()
        label = row["Text"].strip()

        if not filename or not label:
            raise ValueError(f"Empty filename or label: {row}")

        if filename in filenames:
            raise ValueError(f"Duplicate filename: {filename}")

        filenames.add(filename)

        image_path = image_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")


def split_dataset(
    rows: list[dict[str, str]],
    validation_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    shuffled = rows.copy()
    random.Random(seed).shuffle(shuffled)

    validation_size = round(len(shuffled) * validation_ratio)

    validation_rows = shuffled[:validation_size]
    training_rows = shuffled[validation_size:]

    return training_rows, validation_rows


def save_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["Images", "Text"])
        writer.writeheader()
        writer.writerows(rows)


def save_lexicon(path: Path, training_rows: list[dict[str, str]]) -> int:
    lexicon = sorted({
        row["Text"].strip()
        for row in training_rows
    })

    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lexicon) + "\n")

    return len(lexicon)


def prepare_data(
    image_dir: Path = DEFAULT_IMAGE_DIR,
    label_file: Path = DEFAULT_LABEL_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    validation_ratio: float = 0.20,
    seed: int = 42,
) -> None:
    if not 0 < validation_ratio < 1:
        raise ValueError("Validation ratio must be between 0 and 1")

    rows = load_annotations(label_file)
    validate_dataset(rows, image_dir)

    training_rows, validation_rows = split_dataset(
        rows,
        validation_ratio,
        seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    save_csv(output_dir / "train.csv", training_rows)
    save_csv(output_dir / "validation.csv", validation_rows)

    lexicon_size = save_lexicon(
        output_dir / "lexicon.txt",
        training_rows,
    )

    print("Data preparation completed successfully")
    print(f"Total samples: {len(rows)}")
    print(f"Training samples: {len(training_rows)}")
    print(f"Validation samples: {len(validation_rows)}")
    print(f"Unique training labels: {lexicon_size}")
    print(f"Random seed: {seed}")
    print(f"Output directory: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the MedScribe OCR training dataset"
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.20)

    args = parser.parse_args()

    prepare_data(
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
