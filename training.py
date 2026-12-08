import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupShuffleSplit
from PIL import ImageOps
from pathlib import Path

# img preprocessing
# resize to 224x224, convert to tensor, and normalize
preprocess = transforms.Compose([
    transforms.Lambda(
        lambda img: ImageOps.pad(img, (224, 224))
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def train():
    # use GPU acceleration if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # load labeled images
    dataset = datasets.ImageFolder(
        "dataset_cropped",
        transform=preprocess
    )

    classes = dataset.classes
    print("Classes:", classes)

    # group images by original source video
    # prevents frames from same video being split between training and validation sets
    groups = [
        Path(path).stem.rsplit("_", 1)[0]
        for path, label in dataset.samples
    ]

    # split into 80% training and 20% validation
    # without mixing frames from the same video
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    # get indices for training and validation sets
    train_indices, val_indices = next(
        splitter.split(dataset.samples, groups=groups)
    )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    # create data loaders for training and validation
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False
    )

    # load pretrained ResNet18
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # replace final classification layer
    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    model = model.to(device)

    # define loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    num_epochs = 10
    best_accuracy = -1

    # training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # validation
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()

                total += labels.size(0)

        accuracy = correct / total
        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation accuracy: {accuracy:.2%}"
        )

        # save best performing model
        if accuracy > best_accuracy:
            best_accuracy = accuracy

            torch.save({
                "model_state": model.state_dict(),
                "classes": classes
            }, "diving_model.pth")

    print("Training complete.")


if __name__ == "__main__":
    train()
