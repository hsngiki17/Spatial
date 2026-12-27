"""Train the crack classifier and export it for the API.

Fine-tunes MobileNetV3-Small (pretrained on ImageNet) to tell "crack" from "no crack",
then saves it as models/crack_model.onnx.

Data: Concrete Crack Images for Classification (Ozgenel, 2019, CC BY 4.0),
      unpacked into data/cracks/Negative and data/cracks/Positive.
Run:  python -m scripts.train_cracks
"""

import random
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

# --- Settings -------------------------------------------------------------------
DATA_DIR = Path("data/cracks")
MODEL_PATH = Path("models/crack_model.onnx")
ASSETS = Path("tests/assets")                            # Two sample images for the tests
PER_CLASS = {"train": 2000, "val": 500, "test": 500}     # Images per class in each split
EPOCHS = 3
BATCH = 64
torch.manual_seed(42)                                    # Same results every run

# Turn each image into what the network expects (the same steps cracks.py repeats with OpenCV).
transform = transforms.Compose([
    transforms.Resize((224, 224)),                                        # Network input size
    transforms.ToTensor(),                                                # Pixels 0-255 -> 0-1, shape (3, H, W)
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),   # ImageNet colour normalisation
])


# --- Helpers --------------------------------------------------------------------

def make_splits(full):
    """Pick separate train / val / test images, the same number from each class."""
    rng = random.Random(42)
    splits = {name: [] for name in PER_CLASS}
    for label in range(len(full.classes)):                 # 0 = Negative, 1 = Positive
        indices = [i for i, t in enumerate(full.targets) if t == label]
        rng.shuffle(indices)
        start = 0
        for name, count in PER_CLASS.items():             # Consecutive slices never overlap
            splits[name] += indices[start:start + count]
            start += count
    return splits


def accuracy(model, loader):
    """Share of images the model labels correctly."""
    model.eval()                                            # Evaluation mode: no dropout
    correct = total = 0
    with torch.no_grad():                                   # No learning here, so skip gradients
        for images, labels in loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return correct / total


# --- Train, test, export --------------------------------------------------------

def main():
    """Train the last layer, test it on never-seen images, and save the model."""
    full = datasets.ImageFolder(DATA_DIR, transform=transform)   # Folder name = label
    print("Classes:", full.class_to_idx)                         # {'Negative': 0, 'Positive': 1}
    splits = make_splits(full)
    loaders = {name: DataLoader(Subset(full, idx), batch_size=BATCH, shuffle=(name == "train"))
               for name, idx in splits.items()}

    # Start from a network that already understands images; only its last layer learns.
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False                                   # Freeze everything...
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)   # ...then add a new 2-class layer
    optimizer = torch.optim.Adam(model.classifier[3].parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Train: show it every training image, 3 times over.
    for epoch in range(1, EPOCHS + 1):
        model.train()
        model.features.eval()                                     # Keep frozen layers exactly as pretrained
        start = time.perf_counter()
        for images, labels in loaders["train"]:
            optimizer.zero_grad()                                 # Clear the last step's gradients
            loss = loss_fn(model(images), labels)                 # How wrong the predictions are
            loss.backward()                                       # Work out how to adjust the weights
            optimizer.step()                                      # Adjust them
        print(f"Epoch {epoch}: val accuracy {accuracy(model, loaders['val']):.3f} "
              f"({time.perf_counter() - start:.0f} s)")

    print(f"Test accuracy (never-seen images): {accuracy(model, loaders['test']):.3f}")

    # Export to ONNX so the API can run the model without PyTorch.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.eval()
    torch.onnx.export(model, (torch.randn(2, 3, 224, 224),), MODEL_PATH,
                      input_names=["image"], output_names=["logits"],
                      dynamic_shapes={"x": {0: torch.export.Dim("batch")}},   # Any number of tiles at once
                      external_data=False)                                  # Keep everything in one file
    print("Saved", MODEL_PATH)

    # Copy one never-seen test image of each class for the automated tests.
    ASSETS.mkdir(parents=True, exist_ok=True)
    test = splits["test"]
    shutil.copy(full.samples[test[0]][0], ASSETS / "no_crack.jpg")      # First test image: Negative
    shutil.copy(full.samples[test[-1]][0], ASSETS / "crack.jpg")        # Last test image: Positive
    print("Copied sample images to", ASSETS)


if __name__ == "__main__":
    main()
