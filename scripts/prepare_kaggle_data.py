
import csv
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_CSV = ROOT / "data" / "processed" / "validation.csv"
SOURCE_IMAGES = ROOT / "data" / "raw" / "train"
LEXICON_FILE = ROOT / "data" / "processed" / "lexicon.txt"

OUTPUT_DIR = ROOT / "data" / "kaggle_upload"
IMAGE_DIR = OUTPUT_DIR / "validation" / "images"
ZIP_PATH = OUTPUT_DIR / "medscribe_validation.zip"

def main():
    if not VALIDATION_CSV.exists():
        raise FileNotFoundError(VALIDATION_CSV)

    if not SOURCE_IMAGES.exists():
        raise FileNotFoundError(SOURCE_IMAGES)

    if not LEXICON_FILE.exists():
        raise FileNotFoundError(LEXICON_FILE)

    with VALIDATION_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not {"Images", "Text"}.issubset(reader.fieldnames or []):
            raise ValueError("Validation CSV must contain Images and Text columns.")

        rows = list(reader)

    if len(rows) != 889:
        raise ValueError(f"Expected 889 validation records, found {len(rows)}")

    filenames = [row["Images"] for row in rows]

    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames found in validation CSV.")

    missing = [
        name for name in filenames
        if not (SOURCE_IMAGES / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(f"Missing validation images: {missing[:10]}")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    IMAGE_DIR.mkdir(parents=True)

    for filename in filenames:
        shutil.copy2(SOURCE_IMAGES / filename, IMAGE_DIR / filename)

    shutil.copy2(VALIDATION_CSV, OUTPUT_DIR / "validation.csv")
    shutil.copy2(LEXICON_FILE, OUTPUT_DIR / "lexicon.txt")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in OUTPUT_DIR.rglob("*"):
            if path.is_file() and path != ZIP_PATH:
                archive.write(path, path.relative_to(OUTPUT_DIR))

    print("Validation package created successfully.")
    print("Validation records:", len(rows))
    print("Images copied:", len(list(IMAGE_DIR.iterdir())))
    print("Lexicon entries:", sum(1 for _ in LEXICON_FILE.open(encoding="utf-8")))
    print("ZIP:", ZIP_PATH)
    print("ZIP size (MB):", round(ZIP_PATH.stat().st_size / (1024 * 1024), 2))

if __name__ == "__main__":
    main()
