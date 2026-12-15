import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch import nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


MODELS = {
    "resnet": 2048,
    "clip": 512,
    "siglip": 768,
    "dinov2": 768,
}

EMBEDDINGS_DIR = Path("data/embeddings")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"

# Фактические результаты извлечения эмбеддингов
EXTRACTION = {
    "resnet": (60.01, 0.33),
    "clip": (106.81, 0.48),
    "siglip": (107.90, 0.47),
    "dinov2": (125.70, 0.51),
}

SHORT_NAMES = {
    "Gardening": "Gardening",
    "Home Improvements and Repairs": "Home repairs",
    "Housekeeping": "Housekeeping",
    "Landscaping and Outdoor Building": "Landscaping",
}


def evaluate(model_name):
    with np.load(EMBEDDINGS_DIR / f"{model_name}.npz") as data:
        mask = data["splits"] == "test"

        x = torch.from_numpy(data["embeddings"][mask])
        y = torch.from_numpy(data["labels"][mask])
        ids = data["video_ids"][mask]
        classes = data["classes"].tolist()

    assert len(y) == 48

    output = RESULTS_DIR / model_name

    checkpoint = torch.load(
        output / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["model_name"] == model_name
    assert checkpoint["classes"] == classes
    assert checkpoint["input_dim"] == MODELS[model_name]

    model = nn.Linear(
        MODELS[model_name],
        len(classes),
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.inference_mode():
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, y).item()

        predictions = logits.argmax(dim=1).numpy()

        top3 = logits.topk(3, dim=1).indices
        top3_acc = (
            (top3 == y.unsqueeze(1))
            .any(dim=1)
            .float()
            .mean()
            .item()
        )

    targets = y.numpy()
    labels = list(range(len(classes)))

    extraction_time, vram = EXTRACTION[model_name]

    metrics = {
        "model": model_name,
        "embedding_dim": MODELS[model_name],
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": checkpoint["epoch"],
        "val_accuracy": checkpoint["val_accuracy"],
        "test_accuracy": accuracy_score(targets, predictions),
        "precision_macro": precision_score(
            targets, predictions,
            labels=labels, average="macro", zero_division=0,
        ),
        "recall_macro": recall_score(
            targets, predictions,
            labels=labels, average="macro", zero_division=0,
        ),
        "f1_macro": f1_score(
            targets, predictions,
            labels=labels, average="macro", zero_division=0,
        ),
        "top3_accuracy": top3_acc,
        "test_loss": loss,
        "correct": int((targets == predictions).sum()),
        "test_samples": len(targets),
        "extraction_seconds": extraction_time,
        "seconds_per_video": extraction_time / 300,
        "peak_vram_gib": vram,
    }

    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    with open(output / "test_metrics.json", "w") as file:
        json.dump(metrics, file, indent=2)

    with open(output / "classification_report.json", "w") as file:
        json.dump(report, file, indent=2)

    with open(output / "predictions.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "true_class", "predicted_class"])

        for video_id, target, prediction in zip(ids, targets, predictions):
            writer.writerow([
                video_id,
                classes[target],
                classes[prediction],
            ])

    matrix = confusion_matrix(
        targets, predictions, labels=labels
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[SHORT_NAMES.get(c, c) for c in classes],
    ).plot(ax=ax, cmap="Blues", colorbar=False)

    ax.set_title(f"Confusion matrix: {model_name.upper()}")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / f"{model_name}_confusion.png",
        dpi=200,
    )
    plt.close(fig)

    print(f"\n=== {model_name.upper()} ===")

    for key in (
        "test_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "top3_accuracy",
        "test_loss",
    ):
        print(f"{key}: {metrics[key]:.4f}")

    print(f"Correct: {metrics['correct']}/{len(targets)}")

    return metrics


def plot_history(model_name):
    with open(RESULTS_DIR / model_name / "history.json") as file:
        history = json.load(file)

    with open(RESULTS_DIR / model_name / "summary.json") as file:
        summary = json.load(file)

    epochs = [row["epoch"] for row in history]

    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            epochs,
            [row[f"train_{metric}"] for row in history],
            label="Train",
        )

        ax.plot(
            epochs,
            [row[f"val_{metric}"] for row in history],
            label="Validation",
        )

        ax.axvline(
            summary["best_epoch"],
            linestyle="--",
            color="gray",
            label=f"Best epoch: {summary['best_epoch']}",
        )

        ax.set_title(f"{model_name.upper()} — {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())

        if metric == "accuracy":
            ax.set_ylim(0, 1.05)

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            PLOTS_DIR / f"{model_name}_{metric}.png",
            dpi=200,
        )
        plt.close(fig)


def plot_comparison(results):
    names = [row["model"].upper() for row in results]

    metrics = {
        "test_accuracy": "Test Accuracy",
        "f1_macro": "Macro F1",
        "seconds_per_video": "Extraction time per video (s)",
        "peak_vram_gib": "Peak allocated VRAM (GiB)",
    }

    for key, title in metrics.items():
        values = [row[key] for row in results]

        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(names, values)

        ax.bar_label(
            bars,
            labels=[f"{v:.3f}" for v in values],
            padding=4,
        )

        if key in ("test_accuracy", "f1_macro"):
            ax.set_ylim(0, 1.05)
        else:
            ax.set_ylim(0, max(values) * 1.2)

        ax.set_title(title)
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            PLOTS_DIR / f"comparison_{key}.png",
            dpi=200,
        )
        plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for model_name in MODELS:
        results.append(evaluate(model_name))
        plot_history(model_name)

    plot_comparison(results)

    with open(RESULTS_DIR / "comparison.json", "w") as file:
        json.dump(results, file, indent=2)

    with open(
        RESULTS_DIR / "comparison.csv", "w", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n=== FINAL COMPARISON ===")
    print(f"{'Model':<10} {'Accuracy':>10} {'F1':>10} {'Top-3':>10}")

    for row in sorted(
        results,
        key=lambda r: r["test_accuracy"],
        reverse=True,
    ):
        print(
            f"{row['model']:<10} "
            f"{row['test_accuracy']:>10.4f} "
            f"{row['f1_macro']:>10.4f} "
            f"{row['top3_accuracy']:>10.4f}"
        )

    print(f"\nPlots saved to {PLOTS_DIR}")
    print("Comparison saved to results/comparison.csv")


if __name__ == "__main__":
    main()
