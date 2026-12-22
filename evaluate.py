import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)
from pathlib import Path
from tqdm import tqdm
from training import preprocess


DATASET_DIR = "dataset_cropped"
MODEL_PATH = "diving_model.pth"
BATCH_SIZE = 32


def evaluate():

    # use GPU acceleration if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # load saved model parameters and classes
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    # reconstruct original model architecture
    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()

    # load dataset without random augmentation
    dataset = datasets.ImageFolder(
        DATASET_DIR,
        transform=preprocess
    )

    # verify that class labels match the trained model
    if dataset.classes != classes:
        raise ValueError(
            "Dataset classes do not match model classes."
        )

    # group images by original source video
    groups = [
        Path(path).stem.rsplit("_", 1)[0]
        for path, label in dataset.samples
    ]

    # recreate original training/validation split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_indices, val_indices = next(
        splitter.split(
            dataset.samples,
            groups=groups
        )
    )

    # load validation images
    val_dataset = Subset(dataset, val_indices)

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # print dataset statistics
    print("\n--- Dataset statistics ---")
    print("Total images:", len(dataset))
    print("Source videos:", len(set(groups)))
    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))

    print("\nImages per class:")

    for i, name in enumerate(classes):
        count = dataset.targets.count(i)
        print(f"{name:12s}: {count}")

    # store predictions and true labels
    all_predictions = []
    all_labels = []

    criterion = nn.CrossEntropyLoss()

    running_loss = 0
    total = 0

    # evaluate the trained model
    with torch.no_grad():

        for images, labels in tqdm(
            val_loader,
            desc="Evaluating model"
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

    # calculate overall accuracy and loss
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    average_loss = running_loss / total

    print("\n--- Model performance ---")
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Validation loss: {average_loss:.4f}")
    print(f"Validation error: {1 - accuracy:.2%}")

    # calculate precision, recall and F1-score
    print("\n--- Classification report ---")

    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0
    ))

    # export classification report to CSV
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        "classification_report.csv"
    )

    # construct confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes)))
    )

    print("\n--- Confusion matrix ---")
    print(cm)
    print("Class order:", classes)

    # save confusion matrix as CSV
    pd.DataFrame(
        cm,
        index=classes,
        columns=classes
    ).to_csv("confusion_matrix.csv")

    # plot raw confusion matrix
    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title("Diving Position Classification")

    plt.tight_layout()
    plt.savefig(
        "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    # construct normalized confusion matrix
    cm_normalized = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        normalize="true"
    )

    # plot normalized confusion matrix as percentages
    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm_normalized * 100,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=".1f"
    )

    ax.set_title("Normalized Confusion Matrix (%)")

    plt.tight_layout()
    plt.savefig(
        "confusion_matrix_normalized.png",
        dpi=300
    )

    plt.close(fig)

    print("\nEvaluation complete.")
    print("Results saved to:")
    print("  classification_report.csv")
    print("  confusion_matrix.csv")
    print("  confusion_matrix.png")
    print("  confusion_matrix_normalized.png")


if __name__ == "__main__":
    evaluate()
