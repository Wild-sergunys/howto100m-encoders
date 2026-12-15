import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


MODELS = {
    "resnet": 2048,
    "clip": 512,
    "siglip": 768,
    "dinov2": 768,
}

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001

EMBEDDINGS_DIR = Path("data/embeddings")
OUTPUT_DIR = Path("results")


def check_datasets():
    with np.load(EMBEDDINGS_DIR / "resnet.npz") as reference:
        for model, dimension in MODELS.items():
            with np.load(EMBEDDINGS_DIR / f"{model}.npz") as data:
                assert data["embeddings"].shape == (300, dimension)
                assert np.isfinite(data["embeddings"]).all()

                for key in ("labels", "video_ids", "splits", "classes"):
                    assert np.array_equal(data[key], reference[key]), (
                        f"{model}: mismatch in {key}"
                    )

        ids = reference["video_ids"]
        splits = reference["splits"]

        train_ids = set(ids[splits == "train"])
        val_ids = set(ids[splits == "val"])
        test_ids = set(ids[splits == "test"])

        assert not train_ids & val_ids
        assert not train_ids & test_ids
        assert not val_ids & test_ids

    print("Dataset consistency check passed")


def make_loader(data, split, shuffle=False):
    mask = data["splits"] == split

    x = torch.from_numpy(data["embeddings"][mask])
    y = torch.from_numpy(data["labels"][mask])

    return DataLoader(
        TensorDataset(x, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED),
    )


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


def train(model_name, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with np.load(EMBEDDINGS_DIR / f"{model_name}.npz") as data:
        train_loader = make_loader(data, "train", shuffle=True)
        val_loader = make_loader(data, "val")
        classes = data["classes"].tolist()

    input_dim = MODELS[model_name]

    model = nn.Linear(input_dim, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    output = OUTPUT_DIR / model_name
    output.mkdir(parents=True, exist_ok=True)

    best_acc = -1.0
    best_loss = float("inf")
    best_epoch = 0
    history = []

    print(f"\nTraining: {model_name}")
    print(f"Architecture: Linear({input_dim}, {len(classes)})")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        improved = (
            val_acc > best_acc
            or (val_acc == best_acc and val_loss < best_loss)
        )

        if improved:
            best_acc = val_acc
            best_loss = val_loss
            best_epoch = epoch

            torch.save({
                "model_name": model_name,
                "input_dim": input_dim,
                "classes": classes,
                "epoch": epoch,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "state_dict": {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                },
            }, output / "best.pt")

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_acc:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_acc:.4f}"
            )

    with open(output / "history.json", "w") as file:
        json.dump(history, file, indent=2)

    with open(output / "summary.json", "w") as file:
        json.dump({
            "model": model_name,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_acc,
            "best_val_loss": best_loss,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LR,
            "seed": SEED,
        }, file, indent=2)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_acc:.4f}")
    print(f"Saved to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["all", *MODELS],
        default="all",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    check_datasets()

    models = MODELS if args.model == "all" else [args.model]

    for model_name in models:
        train(model_name, device)


if __name__ == "__main__":
    main()
