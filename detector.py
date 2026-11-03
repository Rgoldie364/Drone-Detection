import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

#### 2D CNN model ##############################################################

class DroneRF_CNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # 2D convolution layers
        self.conv_layers = nn.Sequential(
            ## layer 1
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            ## layer 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            ## layer 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        ## feature vector layer
        self.feature_layer = nn.Sequential(nn.Linear(128, 64), nn.ReLU())

        # Final classification layer
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x, return_features=False):

        x = self.conv_layers(x)
        x = self.global_pool(x)
        x = x.flatten(start_dim = 1)

        features = self.feature_layer(x)
        output = self.classifier(features)

        if return_features:
            return output, features

        return output

######## MAHALANOBIS OOD Detector ########################################################

class MahalanobisOOD:

    ## intial contructor
    def __init__(self, regularization=1e-4):
        self.regularization = regularization
        self.class_means = None
        self.inverse_covariance = None
        self.threshold = None

    # fit function
    def fit(self, features, labels, percentile=95):


        features = features.detach().cpu().double()
        labels = labels.detach().cpu().long()

        classes = torch.unique(labels)

        self.class_means = {}

        centered_features = []

        # Calculate one mean vector per class
        for class_id in classes:

            class_features = features[labels == class_id]

            if len(class_features) < 2:
                raise ValueError(f"Class {class_id.item()} needs at least ""two training samples.")

            mean = class_features.mean(dim=0)

            self.class_means[class_id.item()] = mean

            centered_features.append(class_features - mean)

        # Estimate shared within-class covariance
        centered = torch.cat(centered_features, dim=0)

        covariance = (centered.T @ centered) / max(len(centered) - len(classes), 1)

        # Stabilize the covariance matrix
        identity = torch.eye(features.shape[1], dtype=torch.double)

        covariance = covariance + self.regularization * identity

        self.inverse_covariance = torch.linalg.pinv(covariance)

        # Set a preliminary threshold using training data
        distances = self.distance_to_nearest_class(features)

        self.threshold = torch.quantile(distances,percentile / 100.0).item()

        return self

    # distance function that will calculate feature from nearest class.
    def distance_to_nearest_class(self, features):

        features = features.detach().cpu().double()

        distances = []

        for class_id, mean in self.class_means.items():

            difference = features - mean

            # mahalanobis^2 equation
            squared_distance = ((difference @ self.inverse_covariance) * difference).sum(dim=1).clamp(min=0)

            distances.append(torch.sqrt(squared_distance))

        distances = torch.stack(distances, dim=1)

        return distances.min(dim=1).values

    # see if distance is far enough from any other class to be considered its own class.
    def predict(self, features):

        if self.threshold is None:
            raise RuntimeError("Fit the OOD detector first.")

        distances = self.distance_to_nearest_class(features)

        is_unknown = distances > self.threshold

        return is_unknown, distances

#### Training function #########################################
def train_model(model, train_loader, epochs=20, learning_rate=0.001):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=learning_rate
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for spectrograms, labels in train_loader:
            spectrograms = spectrograms.to(device).float()
            labels = labels.to(device).long()

            optimizer.zero_grad()

            outputs = model(spectrograms)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / max(total, 1)
        epoch_accuracy = correct / max(total, 1)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Accuracy: {epoch_accuracy:.4f}"
        )

    return model


############## EXTRACT CNN FEATURES  ############################################


def extract_features(model, data_loader):
    device = next(model.parameters()).device

    model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for spectrograms, labels in data_loader:
            spectrograms = spectrograms.to(device).float()

            _, features = model(
                spectrograms, return_features=True
            )

            all_features.append(features.cpu())
            all_labels.append(labels.cpu())

    return torch.cat(all_features), torch.cat(all_labels)



######################### CLASSIFY NEW SPECTROGRAMS #############################


def classify_spectrograms(model, ood_detector, spectrograms):
    device = next(model.parameters()).device

    model.eval()
    spectrograms = spectrograms.to(device).float()

    with torch.no_grad():
        logits, features = model(
            spectrograms, return_features=True
        )
        probabilities = torch.softmax(logits, dim=1)
        predictions = probabilities.argmax(dim=1)

    is_unknown, distances = ood_detector.predict(features)

    results = []

    for i in range(len(predictions)):
        if is_unknown[i].item():
            label = "Unknown"
        else:
            label = int(predictions[i].item())

        results.append({
            "prediction": label,
            "confidence": probabilities[i].max().item(),
            "mahalanobis_distance": distances[i].item(),
            "is_unknown": is_unknown[i].item()
        })

    return results



###################### CREATE MODEL AND DETECTOR     ##################################


model = DroneRF_CNN(num_classes=4)

ood_detector = MahalanobisOOD()

print(model)
print("\nCNN created.")
print("OOD detector created.")

