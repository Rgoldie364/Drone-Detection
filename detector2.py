
import copy
import torch
import torch.nn as nn
import torch.optim as optim


#### 2D CNN model ##############################################################

class DroneRF_CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # 2D convolution layers
        self.conv_layers = nn.Sequential(
            # input layer
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Layer 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Layer 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Feature vector layer (128 features -> 64 features)
        self.feature_layer = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # Final classification layer
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x, return_features=False):

        # Extract spatial features
        x = self.conv_layers(x)
        x = self.global_pool(x)
        x = x.flatten(start_dim=1)

        # Create the 64-dimensional feature vector
        features = self.feature_layer(x)

        # Predict the class
        output = self.classifier(features)

        if return_features:
            return output, features

        return output


#### MAHALANOBIS OOD DETECTOR ##################################################

class MahalanobisOOD:

    def __init__(self, regularization=1e-4):
        self.regularization = regularization
        self.class_means = None
        self.inverse_covariance = None
        self.threshold = None

    # Fit class means and shared covariance using training features
    def fit(self, features, labels):

        if features.ndim != 2 or len(features) == 0:
            raise ValueError("Features must be a nonempty 2D tensor.")

        if len(features) != len(labels):
            raise ValueError("Features and labels must have the same length.")

        features = features.detach().cpu().double()
        labels = labels.detach().cpu().long()

        if not torch.isfinite(features).all():
            raise ValueError("Features contain NaN or infinite values.")

        classes = torch.unique(labels)

        self.class_means = {}
        centered_features = []

        # Calculate one mean vector per class
        for class_id in classes:

            class_features = features[labels == class_id]

            if len(class_features) < 2:
                raise ValueError(
                    f"Class {class_id.item()} needs at least two training samples."
                )

            mean = class_features.mean(dim=0)

            self.class_means[class_id.item()] = mean

            centered_features.append(class_features - mean)

        # Estimate shared within-class covariance
        centered = torch.cat(centered_features, dim=0)

        covariance = (centered.T @ centered) / max(
            len(centered) - len(classes), 1
        )

        # Stabilize the covariance matrix
        identity = torch.eye(features.shape[1], dtype=torch.double)

        covariance = covariance + self.regularization * identity

        self.inverse_covariance = torch.linalg.pinv(covariance)

        # Threshold is calibrated separately using validation data
        self.threshold = None

        return self

    # Calibrate the threshold using validation features
    def calibrate_threshold(self, validation_features, percentile=95):

        if self.class_means is None or self.inverse_covariance is None:
            raise RuntimeError("Fit the OOD detector before calibration.")

        if not 0 < percentile < 100:
            raise ValueError("Percentile must be between 0 and 100.")

        if len(validation_features) == 0:
            raise ValueError("Validation features cannot be empty.")

        distances = self.distance_to_nearest_class(validation_features)

        self.threshold = torch.quantile(
            distances, percentile / 100.0
        ).item()

        print(f"OOD threshold calibrated: {self.threshold:.4f}")

        return self.threshold

    # Calculate distance from the nearest known class
    def distance_to_nearest_class(self, features):

        if self.class_means is None or self.inverse_covariance is None:
            raise RuntimeError("Fit the OOD detector first.")

        features = features.detach().cpu().double()

        if features.ndim != 2:
            raise ValueError("Features must be a 2D tensor.")

        if not torch.isfinite(features).all():
            raise ValueError("Features contain NaN or infinite values.")

        distances = []

        for class_id, mean in self.class_means.items():

            difference = features - mean

            # Mahalanobis distance squared
            squared_distance = (
                (difference @ self.inverse_covariance) * difference
            ).sum(dim=1).clamp(min=0)

            distances.append(torch.sqrt(squared_distance))

        distances = torch.stack(distances, dim=1)

        # Return distance to the nearest class
        return distances.min(dim=1).values

    # Determine whether a sample is potentially unknown
    def predict(self, features):

        if self.threshold is None:
            raise RuntimeError(
                "Fit and calibrate the OOD detector first."
            )

        distances = self.distance_to_nearest_class(features)

        is_unknown = distances > self.threshold

        return is_unknown, distances


#### VALIDATION FUNCTION #######################################################

def evaluate_model(model, data_loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for spectrograms, labels in data_loader:

            spectrograms = spectrograms.to(device).float()
            labels = labels.to(device).long()

            outputs = model(spectrograms)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        raise ValueError("The validation or test loader is empty.")

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


#### TRAINING FUNCTION #########################################################

def train_model(model, train_loader, val_loader, epochs=20,
                learning_rate=0.001):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=learning_rate
    )

    best_accuracy = -1.0
    best_model_state = None

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        # Training loop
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

        if total == 0:
            raise ValueError("The training loader is empty.")

        epoch_loss = total_loss / total
        epoch_accuracy = correct / total

        # Evaluate using validation data
        val_loss, val_accuracy = evaluate_model(
            model, val_loader, criterion, device
        )

        # Keep the model with the best validation accuracy
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_model_state = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Train Accuracy: {epoch_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

    # Restore the best-performing model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\nBest validation accuracy: {best_accuracy:.4f}")

    return model


#### EXTRACT CNN FEATURES ######################################################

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

    if not all_features:
        raise ValueError("Cannot extract features from an empty data loader.")

    return torch.cat(all_features), torch.cat(all_labels)


#### CLASSIFY NEW SPECTROGRAMS ###############################################

def classify_spectrograms(model, ood_detector, spectrograms):

    device = next(model.parameters()).device

    # Expect [batch, 3, height, width]
    if spectrograms.ndim != 4 or spectrograms.shape[1] != 3:
        raise ValueError(
            "Expected spectrograms with shape [batch, 1, height, width]."
        )

    model.eval()

    spectrograms = spectrograms.to(device).float()

    with torch.no_grad():

        logits, features = model(
            spectrograms, return_features=True
        )

        probabilities = torch.softmax(logits, dim=1)

        predictions = probabilities.argmax(dim=1)

    # Check whether samples are outside the known feature distribution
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


