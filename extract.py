import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm # for progress bar

annotations = pd.read_csv("annotations.csv", keep_default_na=False)

if "extracted" not in annotations.columns:
    annotations["extracted"] = "no"
else:
    annotations["extracted"] = annotations["extracted"].replace("", "no")

video_dir = Path("videos")
output_dir = Path("dataset")

# save every frame
frame_stride = 1
pending_annotations = annotations[annotations["extracted"] != "yes"]

with tqdm(total=len(pending_annotations), desc="Extracting labeled segments") as progress:
    for video_name, group in pending_annotations.groupby("video"):
        video_path = video_dir / video_name

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"Could not open {video_path}")
            progress.update(len(group))
            continue

        group = group.sort_values("start_frame")

        for index, row in group.iterrows():
            label = row["label"]
            start = int(row["start_frame"])
            end = int(row["end_frame"])

            class_dir = output_dir / label
            class_dir.mkdir(parents=True, exist_ok=True)

            # seek to beginning of labeled segment
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            section_extracted = True

            for frame_num in range(start, end + 1):
                success, frame = cap.read()

                if not success:
                    print(f"Could not read frame {frame_num}")
                    section_extracted = False
                    break

                if (frame_num - start) % frame_stride != 0:
                    continue

                filename = (
                    f"{video_path.stem}_{frame_num:07d}.jpg"
                )

                if not cv2.imwrite(str(class_dir / filename), frame):
                    print(f"Could not save frame {frame_num}")
                    section_extracted = False

            if section_extracted:
                annotations.at[index, "extracted"] = "yes"
                annotations.to_csv("annotations.csv", index=False)

            progress.update(1)

        # close video after all its segments are processed
        cap.release()

print("Frame extraction complete.")
