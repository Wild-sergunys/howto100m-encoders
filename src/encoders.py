import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet101, ResNet101_Weights
from transformers import (
    AutoImageProcessor,
    CLIPVisionModelWithProjection,
    SiglipVisionModel,
    Dinov2Model,
)
from tqdm import tqdm


DATA = Path("data")
FRAMES = DATA / "frames"
EMBEDDINGS = DATA / "embeddings"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "clip": "openai/clip-vit-base-patch16",
    "siglip": "google/siglip-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
}


def load_encoder(name):
    if name == "resnet":
        weights = ResNet101_Weights.IMAGENET1K_V2

        model = resnet101(weights=weights)
        model.fc = nn.Identity()
        processor = weights.transforms()

    else:
        model_id = MODELS[name]
        processor = AutoImageProcessor.from_pretrained(model_id)

        if name == "clip":
            model = CLIPVisionModelWithProjection.from_pretrained(model_id)

        elif name == "siglip":
            model = SiglipVisionModel.from_pretrained(model_id)

        else:
            model = Dinov2Model.from_pretrained(model_id)

    model = model.to(DEVICE)
    model.eval()
    model.requires_grad_(False)

    return model, processor


def load_frames(video_id):
    paths = sorted((FRAMES / video_id).glob("*.jpg"))

    if len(paths) != 16:
        raise ValueError(f"{video_id}: expected 16 frames")

    images = []

    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    return images


@torch.inference_mode()
def extract_embedding(name, model, processor, images):
    if name == "resnet":
        inputs = torch.stack([
            processor(image) for image in images
        ]).to(DEVICE)

        features = model(inputs)

    else:
        inputs = processor(
            images=images,
            return_tensors="pt"
        ).to(DEVICE)

        outputs = model(**inputs)

        if name == "clip":
            features = outputs.image_embeds

        elif name == "siglip":
            features = outputs.pooler_output

        else:
            features = outputs.last_hidden_state[:, 0]

    embedding = features.mean(dim=0)

    return embedding.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=["resnet", "clip", "siglip", "dinov2"]
    )

    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()
    name = args.model

    print(f"Device: {DEVICE}")
    print(f"Loading encoder: {name}")

    model, processor = load_encoder(name)

    with open(DATA / "splits.json") as file:
        dataset = json.load(file)

    classes = dataset["classes"]

    embeddings = []
    labels = []
    video_ids = []
    split_names = []

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for split, rows in dataset["splits"].items():
        if args.smoke:
            rows = rows[:2]

        for row in tqdm(rows, desc=split, unit="video"):
            video_id = row["video_id"]

            images = load_frames(video_id)

            embedding = extract_embedding(
                name, model, processor, images
            )

            embeddings.append(embedding)
            labels.append(classes.index(row["label"]))
            video_ids.append(video_id)
            split_names.append(split)

    embeddings = np.stack(embeddings)

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values")

    elapsed = time.perf_counter() - start

    print(f"\nEmbedding shape: {embeddings.shape}")
    print(f"Extraction time: {elapsed:.2f} seconds")
    print(f"Seconds per video: {elapsed / len(embeddings):.3f}")

    if DEVICE == "cuda":
        memory = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Peak allocated VRAM: {memory:.2f} GiB")

    if args.smoke:
        print("Smoke test completed")
        return

    EMBEDDINGS.mkdir(parents=True, exist_ok=True)

    output = EMBEDDINGS / f"{name}.npz"

    np.savez(
        output,
        embeddings=embeddings,
        labels=np.array(labels),
        video_ids=np.array(video_ids),
        splits=np.array(split_names),
        classes=np.array(classes),
    )

    print(f"Saved to {output}")


if __name__ == "__main__":
    main()