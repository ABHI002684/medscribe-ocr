from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data/processed/train.csv"
IMAGE_DIR = ROOT / "data/raw/train"


def main():
    df = pd.read_csv(CSV_PATH)

    widths = []
    heights = []
    file_sizes = []
    intensities = []

    for filename in df["Images"]:
        path = IMAGE_DIR / str(filename)

        with Image.open(path) as img:
            img = img.convert("L")
            widths.append(img.width)
            heights.append(img.height)
            file_sizes.append(path.stat().st_size)

            intensities.append(np.asarray(img).mean())

    stats = pd.DataFrame({
        "width": widths,
        "height": heights,
        "file_size_kb": np.array(file_sizes) / 1024,
        "aspect_ratio": np.array(widths) / np.array(heights),
        "mean_intensity": intensities,
    })

    print("\nIMAGE DIMENSION STATISTICS")
    print(stats[["width", "height"]].describe().round(2))

    print("\nASPECT RATIO STATISTICS")
    print(stats["aspect_ratio"].describe().round(3))

    print("\nFILE SIZE STATISTICS (KB)")
    print(stats["file_size_kb"].describe().round(2))

    print("\nMEAN GRAYSCALE INTENSITY")
    print(stats["mean_intensity"].describe().round(2))

    print("\nIMAGE SIZE FREQUENCIES")
    print(stats[["width", "height"]].value_counts().head(10))

    output = ROOT / "outputs/inspection/image_statistics.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(output, index=False)

    print(f"\nStatistics saved to: {output}")


if __name__ == "__main__":
    main()
