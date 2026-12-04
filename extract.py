import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm

annotations = pd.read_csv("annotations.csv")
print(annotations.columns.tolist())
print(annotations.head())

video_dir = Path("videos")
output_dir = Path("dataset")

# save every frame
frame_stride = 1

with tqdm(total=len(annotations), desc="Extracting labeled segments") as progress:
    for video_name, group in annotations.groupby("video"):
        video_path = video_dir / video_name

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Could not open {video_path}")
            progress.update(len(group))
            continue

        group = group.sort_values("start_frame")

        for _, row in group.iterrows():
            label = row["label"]
            start = int(row["start_frame"])
            end = int(row["end_frame"])

            class_dir = output_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)

            # seek to beginning of labeled segment
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)

            for frame_num in range(start, end + 1):
                success, frame = cap.read()

                if not success:
                    print(f"Could not read frame {frame_num}")
                    break

                if (frame_num - start) % frame_stride != 0:
                    continue

                filename = (
                    f"{video_path.stem}_{frame_num:07d}.jpg"
                )

                cv2.imwrite(str(class_dir / filename), frame)

            progress.update(1)

        # close video after all its segments are processed
        cap.release()

print("Frame extraction complete.")
