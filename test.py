
import random
import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from detector2 import DroneRF_CNN, train_model, evaluate_model


# Dataset settings
DATA_DIR = "rfuav_staging"
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

# Convert images to tensors and normalize them
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Load dataset
dataset = datasets.ImageFolder(
    root=DATA_DIR,
    transform=transform
)

class_names = dataset.classes
num_classes = len(class_names)

print(f"Total images: {len(dataset)}")
print(f"Number of classes: {num_classes}")


# Split dataset into training, validation, and testing
random.seed(42)

class_indices = {}

for index, label in enumerate(dataset.targets):
    if label not in class_indices:
        class_indices[label] = []

    class_indices[label].append(index)

train_indices = []
val_indices = []
test_indices = []

for label, indices in class_indices.items():
    random.shuffle(indices)

    train_end = int(len(indices) * 0.70)
    val_end = train_end + int(len(indices) * 0.15)

    train_indices.extend(indices[:train_end])
    val_indices.extend(indices[train_end:val_end])
    test_indices.extend(indices[val_end:])


# Create dataset subsets
train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)
test_dataset = Subset(dataset, test_indices)


# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("\nDataset Split")
print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Testing images: {len(test_dataset)}")


# Create your CNN
model = DroneRF_CNN(num_classes=num_classes)

print("\nCNN Architecture:")
print(model)


# Train CNN
model = train_model(
    model,
    train_loader,
    val_loader,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE
)


# Evaluate using the test loader
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

test_loss, test_accuracy = evaluate_model(
    model,
    test_loader,
    criterion,
    device
)

print("\nFinal Test Results")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")



