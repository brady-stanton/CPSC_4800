from pathlib import Path
from PIL import Image, ImageOps
from tqdm import tqdm

import csv
import math

video_rois = {
    "practice1": (6, 7, 923, 1506),
    "practice2": (6, 248, 985, 1653),
    "practice3": (299, 213, 893, 1320),
    "practice4": (401, 342, 1079, 1540),
    "practice5": (364, 458, 1065, 1350),
}

def crop_to_roi(image, name):
    x1, y1, x2, y2 = video_rois.get(name, (0, 0, image.width, image.height))
    return image.crop((x1, y1, x2, y2))

def crop_dataset():
    input_dir = Path("dataset")
    output_dir = Path("dataset_cropped")

    image_paths = sorted(input_dir.rglob("*.jpg"))

    failed = []
    successful = 0

    for image_path in tqdm(image_paths, desc="Cropping Images"):
        # preserve original class folder and filename
        relative_path = image_path.relative_to(input_dir)
        output_path = output_dir / relative_path

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # skip previously processed images
        if output_path.exists():
            continue

        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

        video_name = image_path.stem.rsplit("_", 1)[0]

        roi = video_rois.get(video_name)

        cropped = crop_to_roi(image, video_name)

        if cropped is None:
            failed.append(str(image_path))
            continue

        cropped.save(output_path, quality=95)
        successful += 1

    # record unsuccessful detections
    with open("failed_crops.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image"])

        for path in failed:
            writer.writerow([path])

    print(f"\nNew successful crops: {successful}")
    print(f"Failed crops: {len(failed)}")
    print("Cropping complete.")

if __name__ == "__main__":
    crop_dataset()
