
import cv2
from pathlib import Path


def extract_video_frames(video_path, output_dir, max_frames=10):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("The uploaded video contains no readable frames.")

    frame_count = min(max_frames, total_frames)

    if frame_count == 1:
        frame_indices = [0]
    else:
        frame_indices = [
            round(i * (total_frames - 1) / (frame_count - 1))
            for i in range(frame_count)
        ]

    extracted_paths = []

    try:
        for position, frame_index in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = cap.read()

            if not success:
                continue

            frame_path = output_dir / f"frame_{position + 1:02d}.jpg"

            if cv2.imwrite(str(frame_path), frame):
                extracted_paths.append(frame_path)

    finally:
        cap.release()

    if not extracted_paths:
        raise ValueError("Could not extract frames from the uploaded video.")

    return extracted_paths
