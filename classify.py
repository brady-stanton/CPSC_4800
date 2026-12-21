import torch
import torch.nn as nn
from torchvision import models
from PIL import Image, ImageOps
from training import preprocess
from pathlib import Path
import sys

# load saved model
checkpoint = torch.load(
    "diving_model.pth",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

# reconstruct model architecture
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state"])
model.eval()


def classify(image_path):
    image = ImageOps.exif_transpose(
        Image.open(image_path)
    ).convert("RGB")

    # locate and crop diver
    # jk for now don't, if I make an auto-crop later I will add this in
    cropped = image

    if cropped is None:
        raise ValueError("no diver detected in image")

    # preprocess cropped image
    image_tensor = preprocess(cropped)
    image_tensor = image_tensor.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    return {
        label: probability.item()
        for label, probability in zip(
            classes, probabilities
        )
    }

if __name__ == "__main__":
    image_path = Path(sys.argv[1])
    results = classify(image_path)

    predicted_class = max(results, key=results.get)

    print(f"\nPrediction: {predicted_class}")
    print(
        f"Confidence: "
        f"{results[predicted_class]:.2%}"
    )

    print("\nAll positions:")

    for label, confidence in sorted(
        results.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{label:12s}: {confidence:.2%}")
