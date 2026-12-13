
import csv
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE_IMAGES = ROOT / "data" / "raw" / "train"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
OUTPUT = ROOT / "data" / "kaggle_upload" / "training"

IMAGE_DIR = OUTPUT / "train" / "images"
ZIP_PATH = OUTPUT / "medscribe_training.zip"

def main():
    with TRAIN_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 3556:
        raise ValueError(f"Expected 3556 rows, got {len(rows)}")

    missing = [
        row["Images"] for row in rows
        if not (SOURCE_IMAGES / row["Images"]).is_file()
    ]

    if missing:
        raise FileNotFoundError(missing[:10])

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)

    IMAGE_DIR.mkdir(parents=True)

    for row in rows:
        shutil.copy2(
            SOURCE_IMAGES / row["Images"],
            IMAGE_DIR / row["Images"]
        )

    shutil.copy2(TRAIN_CSV, OUTPUT / "train.csv")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
        for path in OUTPUT.rglob("*"):
            if path.is_file() and path != ZIP_PATH:
                z.write(path, path.relative_to(OUTPUT))

    print("Training package created")
    print("Training records:", len(rows))
    print("Images copied:", len(list(IMAGE_DIR.glob("*.jpg"))))
    print("ZIP:", ZIP_PATH)
    print("Size MB:", round(ZIP_PATH.stat().st_size / 1048576, 2))

if __name__ == "__main__":
    main()
