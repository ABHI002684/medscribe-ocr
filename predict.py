
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def parse_args():
    parser = argparse.ArgumentParser(description="Handwritten prescription OCR")
    parser.add_argument("--images", required=True, help="Directory containing input images")
    parser.add_argument("--lexicon", required=True, help="Path to training-derived lexicon")
    parser.add_argument("--out", required=True, help="Output predictions CSV")
    return parser.parse_args()


def main():
    args = parse_args()

    image_dir = Path(args.images)
    lexicon_path = Path(args.lexicon)
    output_path = Path(args.out)
    checkpoint_dir = Path("models/checkpoints/best_model")

    for path in (image_dir, lexicon_path, checkpoint_dir):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    )

    if not image_paths:
        raise ValueError(f"No supported images found in {image_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")

    processor = TrOCRProcessor.from_pretrained(str(checkpoint_dir))
    model = VisionEncoderDecoderModel.from_pretrained(str(checkpoint_dir))
    model.to(device)
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(image_paths)} images...")

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["filename", "prediction"])

        with torch.inference_mode():
            for index, image_path in enumerate(image_paths, start=1):
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    pixel_values = processor(
                        images=image, return_tensors="pt"
                    ).pixel_values.to(device)

                generated_ids = model.generate(
                    pixel_values,
                    max_new_tokens=32,
                    num_beams=4,
                )

                prediction = processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0].strip()

                writer.writerow([image_path.name, prediction])

                if index % 50 == 0 or index == len(image_paths):
                    print(f"Processed {index}/{len(image_paths)}")

    print(f"Predictions saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
