import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image


MODELS = ["resnet", "clip", "siglip", "dinov2"]
RESULTS = Path("results")
FRAMES = Path("data/frames")
OUTPUT = RESULTS / "errors"

SHORT = {
    "Gardening": "Gardening",
    "Home Improvements and Repairs": "Home repairs",
    "Housekeeping": "Housekeeping",
    "Landscaping and Outdoor Building": "Landscaping",
}

videos = {}

for model in MODELS:
    path = RESULTS / model / "predictions.csv"

    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            video_id = row["video_id"]

            item = videos.setdefault(video_id, {
                "video_id": video_id,
                "true_class": row["true_class"],
                "predictions": {},
            })

            assert item["true_class"] == row["true_class"]

            item["predictions"][model] = row["predicted_class"]

for item in videos.values():
    assert len(item["predictions"]) == len(MODELS)

    item["errors"] = sum(
        prediction != item["true_class"]
        for prediction in item["predictions"].values()
    )

OUTPUT.mkdir(parents=True, exist_ok=True)

selected = []

for label in SHORT:
    candidates = [
        item for item in videos.values()
        if item["true_class"] == label
        and item["errors"] > 0
    ]

    candidates.sort(
        key=lambda x: (-x["errors"], x["video_id"])
    )

    selected.extend(candidates[:2])

for item in selected:
    video_id = item["video_id"]
    true_class = item["true_class"]

    paths = sorted((FRAMES / video_id).glob("*.jpg"))

    assert len(paths) == 16

    fig, axes = plt.subplots(1, 4, figsize=(14, 5))

    for ax, index in zip(axes, [0, 5, 10, 15]):
        with Image.open(paths[index]) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(f"Frame {index + 1}")
        ax.axis("off")

    fig.suptitle(
        f"Video: {video_id} | True: {SHORT[true_class]}",
        fontsize=15,
    )

    for i, model in enumerate(MODELS):
        prediction = item["predictions"][model]
        correct = prediction == true_class

        fig.text(
            0.25 + (i % 2) * 0.5,
            0.13 - (i // 2) * 0.06,
            f"{model.upper()}: {SHORT[prediction]}",
            color="green" if correct else "red",
            ha="center",
            fontsize=12,
        )

    fig.subplots_adjust(bottom=0.22, top=0.85)

    fig.savefig(
        OUTPUT / f"{video_id}.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"{video_id}: {true_class} | "
        f"errors: {item['errors']}/4"
    )

with open(OUTPUT / "examples.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "video_id", "true_class", *MODELS, "errors"
    ])

    for item in selected:
        writer.writerow([
            item["video_id"],
            item["true_class"],
            *[item["predictions"][m] for m in MODELS],
            item["errors"],
        ])

print(f"\nSaved {len(selected)} examples to {OUTPUT}")
