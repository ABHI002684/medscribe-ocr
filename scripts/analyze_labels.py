
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data/processed/train.csv"
OUTPUT_DIR = ROOT / "outputs/inspection"


def main():
    df = pd.read_csv(CSV_PATH)
    labels = df["Text"].astype(str).str.strip()

    print("\nLABEL STATISTICS")
    print(f"Total samples: {len(labels)}")
    print(f"Unique labels: {labels.nunique()}")
    print(f"Average label length: {labels.str.len().mean():.2f}")
    print(f"Minimum label length: {labels.str.len().min()}")
    print(f"Maximum label length: {labels.str.len().max()}")

    print("\nTOP 20 MOST FREQUENT LABELS")
    print(labels.value_counts().head(20).to_string())

    print("\nLABEL FREQUENCY DISTRIBUTION")
    frequencies = labels.value_counts()
    print(f"Labels appearing once: {(frequencies == 1).sum()}")
    print(f"Labels appearing 2-5 times: {frequencies.between(2, 5).sum()}")
    print(f"Labels appearing more than 5 times: {(frequencies > 5).sum()}")

    print("\nLABEL LENGTH DISTRIBUTION")
    print(labels.str.len().describe().round(2))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frequency_df = frequencies.rename_axis("medicine_name").reset_index(name="count")
    frequency_df.to_csv(OUTPUT_DIR / "label_frequencies.csv", index=False)

    print("\nSaved: outputs/inspection/label_frequencies.csv")


if __name__ == "__main__":
    main()
