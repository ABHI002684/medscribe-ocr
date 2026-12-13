from pathlib import Path
import random

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "train"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "inspection" / "training_samples.png"

SAMPLE_COUNT = 24
COLUMNS = 4
CELL_WIDTH = 300
IMAGE_HEIGHT = 160
LABEL_HEIGHT = 55
PADDING = 12


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found: {CSV_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Training image directory not found: {IMAGE_DIR}")

    df = pd.read_csv(CSV_PATH)

    required_columns = {"Images", "Text"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_columns}")

    if df.empty:
        raise ValueError("Training CSV contains no samples.")

    samples = df.sample(
        n=min(SAMPLE_COUNT, len(df)),
        random_state=42
    ).reset_index(drop=True)

    rows = (len(samples) + COLUMNS - 1) // COLUMNS

    canvas_width = COLUMNS * CELL_WIDTH + (COLUMNS + 1) * PADDING
    canvas_height = rows * (IMAGE_HEIGHT + LABEL_HEIGHT) + (rows + 1) * PADDING

    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    for index, row in samples.iterrows():
        filename = str(row["Images"])
        label = str(row["Text"])

        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            print(f"Skipping missing image: {filename}")
            continue

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((CELL_WIDTH - 20, IMAGE_HEIGHT - 20))

            x = PADDING + (index % COLUMNS) * (CELL_WIDTH + PADDING)
            y = PADDING + (index // COLUMNS) * (IMAGE_HEIGHT + LABEL_HEIGHT + PADDING)

            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = y + (IMAGE_HEIGHT - image.height) // 2

            canvas.paste(image, (image_x, image_y))

        display_label = label if len(label) <= 42 else label[:39] + "..."

        draw.text(
            (x + 8, y + IMAGE_HEIGHT + 5),
            f"{index + 1}. {display_label}",
            fill="black"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT_PATH)

    print("Sample inspection completed.")
    print(f"Samples selected: {len(samples)}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
