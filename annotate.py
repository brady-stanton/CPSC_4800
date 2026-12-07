import cv2
import pandas as pd
from pathlib import Path
import sys

video_path = Path(sys.argv[1])
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frame_num = 0
start_frame = None
playing = False
annotations = []

labels = {
    ord("t"): "tuck",
    ord("p"): "pike",
    ord("w"): "twisting",
    ord("i"): "straight",
    ord("o"): "other"
}

while True:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    success, frame = cap.read()

    if not success:
        break

    # resize preview without modifying the source video
    h, w = frame.shape[:2]
    preview = cv2.resize(frame, (1000, int(h * 1000 / w)))

    # display frame number and total frames
    cv2.putText(
        preview,
        f"Frame: {frame_num} / {total_frames - 1}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    # display start frame if it has been set
    if start_frame is not None:
        cv2.putText(
            preview,
            f"Start: {start_frame}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    cv2.imshow("Diving Annotator", preview)

    # set delay based on fps and whether the video is playing
    delay = max(0.1, int(1000 / fps)) if playing else 0
    key = cv2.waitKey(delay) & 0xFF # waitKey returns a 32-bit integer, we only want the last 8 bits

    if key == ord("q"): # quit
        break

    elif key == ord(" "): # pause toggle
        playing = not playing

    elif key == ord("d"): # next frame
        frame_num += 1
        playing = False

    elif key == ord("a"): # previous frame
        frame_num -= 1
        playing = False

    elif key == ord("h"): # skip forward 60 frames
        frame_num += 60

    elif key == ord("f"): # skip backward 60 frames
        frame_num -= 60

    elif key == ord("l"): # skip forward 180 frames
        frame_num += 180

    elif key == ord("j"): # skip backward 180 frames
        frame_num -= 180

    elif key == ord("s"): # set start frame
        start_frame = frame_num
        playing = False

    elif key in labels and start_frame is not None: # save annotation
        if frame_num >= start_frame:
            annotations.append({
                "video": video_path.name,
                "start_frame": start_frame,
                "end_frame": frame_num,
                "label": labels[key],
                "extracted": "no"
            })

            print("Saved:", annotations[-1])
            start_frame = None
            playing = False

    elif playing: # if playing, advance to next frame
        frame_num += 2

    frame_num = max(0, min(frame_num, total_frames - 1))

cap.release()
cv2.destroyAllWindows()

output = Path("annotations.csv")

if annotations:
    pd.DataFrame(annotations).to_csv(
        output,
        mode="a",
        header=not output.exists(),
        index=False
    )
