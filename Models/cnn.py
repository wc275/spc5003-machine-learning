"""
SPC5003 Machine Learning - Model 4: Convolutional Neural Network

Classifies synthetic tyre tread images as normal or defective
using a PyTorch convolutional neural network.
"""

import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader



# SYNTHETIC IMAGE GENERATION

def generate_data(n_samples=2000, image_size=32, seed=42):

    # Set random seed
    rng = np.random.default_rng(seed)

    # Initialise images and labels
    X = np.zeros(
        (n_samples, image_size, image_size),
        dtype=np.float32
    )

    y = np.zeros(n_samples, dtype=np.int64)

    # Generate balanced class labels
    y[n_samples // 2:] = 1
    rng.shuffle(y)

    # Generate tyre tread images
    for i in range(n_samples):

        # Randomise rubber brightness
        brightness = rng.uniform(0.45, 0.75)

        image = np.full(
            (image_size, image_size),
            brightness
        )

        # Randomise groove spacing
        spacing = rng.integers(5, 9)
        offset = rng.integers(0, spacing)

        # Generate vertical tread grooves
        for col in range(offset, image_size, spacing):

            width = rng.integers(1, 3)

            image[:, col:col + width] *= 0.45

        # Generate horizontal tread grooves
        for row in range(offset, image_size, spacing):

            image[row:row + 1, :] *= 0.65

        # Add irregular cracks to defective tyres
        if y[i] == 1:

            row = rng.integers(3, 12)
            col = rng.integers(4, image_size - 4)
            crack_length = rng.integers(8, 19)

            # Generate irregular crack path
            for step in range(crack_length):

                if 0 <= row < image_size and 0 <= col < image_size:

                    image[row, col] *= 0.15

                    if col + 1 < image_size:
                        image[row, col + 1] *= 0.3

                row += 1
                col += rng.integers(-1, 2)

        # Add random image noise
        noise = rng.normal(
            0, 0.06, (image_size, image_size)
        )

        image += noise

        # Keep pixel values between 0 and 1
        X[i] = np.clip(image, 0, 1)

    return X, y

# IMAGE EXPLORATION

def explore_data(X, y, seed=42):

    # Set random seed
    rng = np.random.default_rng(seed)

    # Find images from each class
    normal_indices = np.where(y == 0)[0]
    defective_indices = np.where(y == 1)[0]

    # Select random examples
    normal_samples = rng.choice(
        normal_indices, size=5, replace=False
    )

    defective_samples = rng.choice(
        defective_indices, size=5, replace=False
    )

    # Create image grid
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))

    # Display normal tyres
    for i, index in enumerate(normal_samples):

        axes[0, i].imshow(
            X[index], cmap="gray", vmin=0, vmax=1
        )

        axes[0, i].set_title("Normal Tread")
        axes[0, i].axis("off")

    # Display defective tyres
    for i, index in enumerate(defective_samples):

        axes[1, i].imshow(
            X[index], cmap="gray", vmin=0, vmax=1
        )

        axes[1, i].set_title("Defective Tread")
        axes[1, i].axis("off")

    # Configure figure
    fig.suptitle(
        "Synthetic Tyre Tread Image Examples",
        fontsize=16
    )

    # Save figure
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.subplots_adjust(hspace=0.35)
    plt.savefig(
        "Results/cnn_data_exploration.png",
        dpi=300
    )

    plt.close()

    # Compare class brightness
    print("\nImage Class Comparison:")
    print(f"Normal mean pixel value: {X[y == 0].mean():.4f}")
    print(f"Defective mean pixel value: {X[y == 1].mean():.4f}")

    print("\nData exploration figure saved.")


# DATA PREPROCESSING

def preprocess_data(X, y, seed=42):

    # Split training and remaining data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=seed,
        stratify=y
    )

    # Split validation and test data
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp
    )

    # Display dataset splits
    print("\nDataset Splits:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Check class proportions
    print("\nDefect Rates:")
    print(f"Training: {np.mean(y_train):.2%}")
    print(f"Validation: {np.mean(y_val):.2%}")
    print(f"Testing: {np.mean(y_test):.2%}")

    # Convert images to tensors
    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).unsqueeze(1)

    X_val = torch.tensor(
        X_val, dtype=torch.float32
    ).unsqueeze(1)

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).unsqueeze(1)

    # Convert labels to integer tensors
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val = torch.tensor(y_val, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Display tensor information
    print("\nTensor Check:")
    print("Training images:", X_train.shape)
    print("Validation images:", X_val.shape)
    print("Testing images:", X_test.shape)
    print("Training labels:", y_train.shape)
    print("Image data type:", X_train.dtype)
    print("Label data type:", y_train.dtype)

    return X_train, X_val, X_test, y_train, y_val, y_test

def create_data_loaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size=32
):

    # Create tensor datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Display batch information
    print("\nData Loader Information:")
    print("Batch size:", batch_size)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    return train_loader, val_loader, test_loader


# CNN ARCHITECTURE

class CNN(nn.Module):

    def __init__(self):

        # Initialise parent class
        super().__init__()

        # Define convolutional layers
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Define classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, X):

        # Extract image features
        X = self.features(X)

        # Generate output logits
        return self.classifier(X)

    def predict_proba(self, X):

        # Convert logits into probabilities
        self.eval()

        with torch.no_grad():
            return torch.softmax(self.forward(X), dim=1)

    def predict(self, X):

        # Select most probable class
        probabilities = self.predict_proba(X)

        return torch.argmax(probabilities, dim=1)


# LOSS FUNCTION AND OPTIMISER


def setup_training(model, learning_rate=0.001):

    # Define classification loss
    criterion = nn.CrossEntropyLoss()

    # Initialise Adam optimiser
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    return criterion, optimiser

def calculate_loss(model, data_loader, criterion):

    # Enable evaluation mode
    model.eval()

    # Initialise loss total
    total_loss = 0.0

    # Evaluate batches
    with torch.no_grad():

        for images, labels in data_loader:

            # Generate logits
            logits = model(images)

            # Calculate batch loss
            loss = criterion(logits, labels)

            # Accumulate sample-weighted loss
            total_loss += loss.item() * images.size(0)

    # Return average loss
    return total_loss / len(data_loader.dataset)


# MODEL TRAINING

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimiser,
    epochs=30
):

    # Store losses
    train_losses = []
    val_losses = []

    # Track best model
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None

    # Training loop
    for epoch in range(epochs):

        # Enable training mode
        model.train()

        # Process training batches
        for images, labels in train_loader:

            # Clear previous gradients
            optimiser.zero_grad()

            # Forward pass
            logits = model(images)

            # Calculate loss
            loss = criterion(logits, labels)

            # Backpropagation
            loss.backward()

            # Update parameters
            optimiser.step()

        # Calculate epoch losses
        train_loss = calculate_loss(
            model, train_loader, criterion
        )

        val_loss = calculate_loss(
            model, val_loader, criterion
        )

        # Record losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save best model parameters
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())

        # Display training progress
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}",
            flush=True
        )

    # Restore best model parameters
    model.load_state_dict(best_weights)

    # Display best checkpoint
    print("\nBest Model Checkpoint:")
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.6f}")

    return train_losses, val_losses, best_epoch

# CONVERGENCE VISUALISATION

def plot_convergence(train_losses, val_losses, best_epoch):

    # Define epoch numbers
    epochs = np.arange(1, len(train_losses) + 1)

    # Create loss figure
    plt.figure(figsize=(10, 6))

    # Plot training and validation losses
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    # Highlight best epoch
    plt.axvline(
        x=best_epoch,
        color="red",
        linestyle="--",
        label=f"Best Epoch ({best_epoch})"
    )

    # Configure graph
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("CNN - Training and Validation Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)

    # Save figure
    plt.tight_layout()
    plt.savefig("Results/cnn_loss_curve.png", dpi=300)
    plt.close()

    print("\nLoss curve saved.")


# TEST SET EVALUATION

def evaluate_model(model, test_loader, criterion):

    # Enable evaluation mode
    model.eval()

    # Store test results
    all_labels = []
    all_predictions = []
    all_probabilities = []

    # Generate test predictions
    with torch.no_grad():

        for images, labels in test_loader:

            # Generate logits and probabilities
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            # Select predicted classes
            predictions = torch.argmax(probabilities, dim=1)

            # Store batch results
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    # Convert results to arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probabilities)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)

    # Calculate test loss and baseline
    test_loss = calculate_loss(model, test_loader, criterion)
    baseline = np.mean(y_true == 0)

    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Display evaluation results
    print("\nTest Set Evaluation:")
    print(f"Baseline accuracy: {baseline:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Test loss: {test_loss:.6f}")

    # Display confusion matrix
    print("\nConfusion Matrix:")
    print(cm)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    # Create confusion matrix figure
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Defective"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    # Configure and save figure
    plt.title("CNN - Tyre Tread Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "Results/cnn_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nConfusion matrix saved.")

# MAIN PROGRAM

if __name__ == "__main__":

    # Set PyTorch random seed
    torch.manual_seed(42)

    # Generate synthetic images
    X, y = generate_data()

    # Display dataset dimensions
    print("Image dataset shape:", X.shape)
    print("Target array shape:", y.shape)

    # Display image dimensions
    print("\nImage Information:")
    print("Image height:", X.shape[1])
    print("Image width:", X.shape[2])
    print("Image channels: 1")
    print("Image data type:", X.dtype)

    # Display pixel statistics
    print("\nPixel Statistics:")
    print(f"Minimum pixel value: {X.min():.4f}")
    print(f"Maximum pixel value: {X.max():.4f}")
    print(f"Mean pixel value: {X.mean():.4f}")

    # Display class distribution
    print("\nDataset Summary:")
    print("Normal tyres:", np.sum(y == 0))
    print("Defective tyres:", np.sum(y == 1))
    print(f"Defect rate: {np.mean(y):.2%}")

    # Display first five labels
    print("\nFirst five labels:")
    print(y[:5])

    # Explore synthetic images
    explore_data(X, y)

    # Preprocess dataset
    X_train, X_val, X_test, y_train, y_val, y_test = (
        preprocess_data(X, y)
    )

    # Create data loaders
    train_loader, val_loader, test_loader = (
        create_data_loaders(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test
        )
    )

    # Initialise CNN
    model = CNN()

    # Display model architecture
    print("\nModel Architecture:")
    print(model)

    # Count trainable parameters
    total_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    # Enable evaluation mode
    model.eval()

    # Test feature extraction
    with torch.no_grad():

        feature_maps = model.features(X_train[:5])
        initial_logits = model(X_train[:5])

    # Display feature map dimensions
    print("\nFeature Map Shape:")
    print(feature_maps.shape)

    # Display initial logits
    print("\nInitial Logits:")
    print(initial_logits)

    # Display initial probabilities
    print("\nInitial Class Probabilities:")
    print(model.predict_proba(X_train[:5]))

    # Display initial predictions
    print("\nInitial Predictions:")
    print(model.predict(X_train[:5]))

    # Set up loss and optimiser
    criterion, optimiser = setup_training(model)

    # Display training configuration
    print("\nTraining Configuration:")
    print("Loss function:", criterion)
    print("Optimiser:", type(optimiser).__name__)
    print("Learning rate:", optimiser.param_groups[0]["lr"])

    # Calculate initial losses
    initial_train_loss = calculate_loss(
        model, train_loader, criterion
    )

    initial_val_loss = calculate_loss(
        model, val_loader, criterion
    )

    # Display initial losses
    print("\nInitial Cross-Entropy:")
    print(f"Training loss: {initial_train_loss:.6f}")
    print(f"Validation loss: {initial_val_loss:.6f}")

    # Train convolutional neural network
    print("\nTraining CNN Model:")

    train_losses, val_losses, best_epoch = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimiser,
        epochs=30
    )

    # Display final epoch losses
    print("\nFinal Epoch Cross-Entropy:")
    print(f"Training loss: {train_losses[-1]:.6f}")
    print(f"Validation loss: {val_losses[-1]:.6f}")

    # Retrieve selected model losses
    best_train_loss = train_losses[best_epoch - 1]
    best_val_loss = val_losses[best_epoch - 1]

    # Display selected model losses
    print("\nSelected Model Losses:")
    print(f"Training loss: {best_train_loss:.6f}")
    print(f"Validation loss: {best_val_loss:.6f}")

    # Calculate training loss reduction
    train_reduction = (
        (initial_train_loss - best_train_loss)
        / initial_train_loss
    ) * 100

    # Calculate validation loss reduction
    val_reduction = (
        (initial_val_loss - best_val_loss)
        / initial_val_loss
    ) * 100

    print("\nSelected Model Loss Reduction:")
    print(f"Training: {train_reduction:.2f}%")
    print(f"Validation: {val_reduction:.2f}%")

    # Plot convergence
    plot_convergence(train_losses, val_losses, best_epoch)

    # Evaluate selected model
    evaluate_model(model, test_loader, criterion)


# ============================================================
# VIVA NOTES
# ============================================================

# Model purpose:
# Classifies synthetic tyre tread images as normal or defective.

# Dataset:
# 2000 grayscale images with a resolution of 32 x 32 pixels.
# Class 0 represents normal tread.
# Class 1 represents defective tread.
# Random grooves, brightness, noise and cracks create variation.

# Preprocessing:
# 70% training, 15% validation and 15% testing.
# Stratification maintains equal class proportions.
# Pixel values are already between 0 and 1.
# Unsqueeze adds the grayscale channel dimension.

# CNN architecture:
# Two convolutional layers with 16 and 32 filters.
# ReLU introduces nonlinearity.
# Max pooling reduces spatial dimensions.
# Flatten converts feature maps into a vector.
# Fully connected layers perform classification.
# Dropout helps reduce overfitting.
# Total trainable parameters: 136066.

# Loss function:
# CrossEntropyLoss measures classification error.
# It receives raw logits and integer class labels.
# Softmax is used to obtain class probabilities.

# Training:
# Adam optimiser with a learning rate of 0.001.
# 30 epochs using mini-batches of 32 images.
# Backpropagation calculates parameter gradients.
# Adam updates parameters after each training batch.

# Checkpointing:
# The model with the lowest validation loss is retained.
# Best epoch: 21.
# Best validation loss: 0.000948.
# Test data is not used to select the checkpoint.

# Convergence:
# Training loss reduced by 99.95%.
# Validation loss reduced by 99.86%.
# Both losses decreased significantly during training.
# Logarithmic scaling makes small losses easier to compare.

# Evaluation:
# Test accuracy: 99.67%.
# Precision: 100%.
# Recall: 99.33%.
# F1-score: 0.9967.
# ROC-AUC: 1.0000.
# 299 out of 300 test images correctly classified.

# Confusion matrix:
# True negatives: 150.
# False positives: 0.
# False negatives: 1.
# True positives: 149.

# Limitations:
# Synthetic images are simpler than real tyre photographs.
# Brightness differences could provide a shortcut.
# Real-world performance has not been established.

# Improvements:
# Use real tyre photographs.
# Introduce more varied defects and tread patterns.
# Test under different lighting and camera conditions.