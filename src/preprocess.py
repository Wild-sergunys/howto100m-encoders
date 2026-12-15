import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


DATA = Path("data")
VIDEOS = DATA / "videos"
FRAMES = DATA / "frames"

SEED = 42
NUM_FRAMES = 16


def load_selection():
    with open(DATA / "selected.jsonl", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def create_splits(rows):
    groups = defaultdict(list)

    for row in rows:
        groups[row["label"]].append(row["video_id"])

    rng = random.Random(SEED)

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    for label, video_ids in sorted(groups.items()):
        video_ids = sorted(video_ids)

        if len(video_ids) != 75:
            raise ValueError(f"{label}: expected 75 videos")

        rng.shuffle(video_ids)

        parts = {
            "train": video_ids[:52],
            "val": video_ids[52:63],
            "test": video_ids[63:],
        }

        for split, ids in parts.items():
            for video_id in ids:
                splits[split].append({
                    "video_id": video_id,
                    "label": label,
                })

    result = {
        "classes": sorted(groups),
        "splits": splits,
    }

    with open(DATA / "splits.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return splits


def extract_frames(video_id):
    video_path = VIDEOS / f"{video_id}.mp4"
    output_dir = FRAMES / video_id
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < NUM_FRAMES:
            raise RuntimeError(f"Not enough frames: {video_id}")

        positions = (
            (np.arange(NUM_FRAMES) + 0.5)
            * total_frames / NUM_FRAMES
        ).astype(int)

        for index, position in enumerate(positions):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))

            ok, frame = cap.read()

            if not ok or frame is None:
                raise RuntimeError(
                    f"Cannot decode {video_id}, frame {position}"
                )

            output_path = output_dir / f"{index:02d}.jpg"

            saved = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )

            if not saved:
                raise RuntimeError(f"Cannot save {output_path}")

    finally:
        cap.release()


def main():
    rows = load_selection()

    if len(rows) != 300:
        raise ValueError("Expected 300 videos")

    if len({row["video_id"] for row in rows}) != 300:
        raise ValueError("Duplicate video IDs")

    splits = create_splits(rows)

    print("Dataset splits:")

    for name, items in splits.items():
        print(f"{name}: {len(items)} videos")

    print("\nExtracting frames...")

    for row in tqdm(rows, unit="video"):
        extract_frames(row["video_id"])

    print(f"\nDone: {len(rows) * NUM_FRAMES} frames")


if __name__ == "__main__":
    main()