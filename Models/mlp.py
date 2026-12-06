"""
SPC5003 Machine Learning - Model 3: Multi-layer Perceptron

Predicts vehicle mechanical faults using synthetic data
and a PyTorch neural network.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import copy

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from utils import prepare_data, plot_loss



# SYNTHETIC DATA GENERATION


def generate_data(n_samples=2000, seed=42):

    # Set random seed
    rng = np.random.default_rng(seed)

    # Generate vehicle features
    temperature = rng.uniform(75, 125, n_samples)
    mileage = rng.uniform(5000, 150000, n_samples)
    months_since_service = rng.integers(1, 37, n_samples)
    oil_level = rng.uniform(20, 100, n_samples)
    vibration = rng.uniform(0.5, 8, n_samples)

    # Nonlinear risk factors
    heat_risk = (np.maximum(temperature - 95, 0) / 15) ** 2
    oil_risk = (1 - oil_level / 100) ** 2
    vibration_risk = (vibration / 8) ** 2

    # Interactions between features
    heat_oil_interaction = heat_risk * oil_risk
    wear_interaction = (
        (mileage / 150000) * (months_since_service / 36)
    )

    # Calculate mechanical fault risk
    risk_score = (
        -3.5
        + 0.8 * heat_risk
        + 1.5 * oil_risk
        + 2.0 * vibration_risk
        + 3.0 * heat_oil_interaction
        + 2.0 * wear_interaction
    )

    # Convert risk scores into probabilities
    probabilities = 1 / (1 + np.exp(-risk_score))

    # Generate binary fault labels
    y = rng.binomial(1, probabilities)

    # Combine input features
    X = np.column_stack((
        temperature,
        mileage,
        months_since_service,
        oil_level,
        vibration
    ))

    return X, y


# DATA EXPLORATION

def explore_data(X, y):

    # Define feature names
    feature_names = [
        "Engine Temperature (°C)",
        "Mileage (miles)",
        "Months Since Service",
        "Engine Oil Level (%)",
        "Engine Vibration (mm/s)"
    ]

    # Separate vehicles by outcome
    no_fault = X[y == 0]
    fault = X[y == 1]

    # Compare feature averages
    print("\nFeature Comparison:")

    for i, name in enumerate(feature_names):

        print(f"\n{name}:")
        print(f"  No fault mean: {no_fault[:, i].mean():.2f}")
        print(f"  Fault mean: {fault[:, i].mean():.2f}")

    # Create exploration figure
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes = axes.flatten()

    # Plot feature distributions
    for i, name in enumerate(feature_names):

        ax = axes[i]

        # Use shared histogram bins
        bins = np.linspace(X[:, i].min(), X[:, i].max(), 21)

        ax.hist(
            no_fault[:, i],
            bins=bins,
            alpha=0.6,
            color="green",
            density=True,
            label="No Fault"
        )

        ax.hist(
            fault[:, i],
            bins=bins,
            alpha=0.6,
            color="red",
            density=True,
            label="Fault"
        )

        ax.set_xlabel(name)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)

    # Set readable mileage ticks
    axes[1].set_xticks(np.arange(0, 150001, 30000))

    # Visualise temperature and oil interaction
    axes[5].scatter(
        no_fault[:, 0],
        no_fault[:, 3],
        color="green",
        alpha=0.3,
        s=12,
        label="No Fault"
    )

    axes[5].scatter(
        fault[:, 0],
        fault[:, 3],
        color="red",
        alpha=0.3,
        s=12,
        label="Fault"
    )

    axes[5].set_xlabel("Engine Temperature (°C)")
    axes[5].set_ylabel("Engine Oil Level (%)")
    axes[5].set_title("Temperature and Oil Interaction")
    axes[5].legend()
    axes[5].grid(alpha=0.3)

    # Save exploration figure
    fig.suptitle("Vehicle Features by Mechanical Fault Outcome")

    plt.tight_layout()
    plt.savefig("Results/mlp_data_exploration.png", dpi=300)
    plt.close()

    print("\nData exploration figure saved.")


# DATA PREPROCESSING

def preprocess_data(X, y):

    # Split and standardise data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = (
        prepare_data(X, y, stratify=True)
    )

    # Display dataset splits
    print("\nDataset Splits:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Check class proportions
    print("\nFault Rates:")
    print(f"Training: {np.mean(y_train):.2%}")
    print(f"Validation: {np.mean(y_val):.2%}")
    print(f"Testing: {np.mean(y_test):.2%}")

    # Check standardisation
    print("\nStandardisation Check:")
    print("Training means:", np.round(X_train.mean(axis=0), 4))
    print("Training stds:", np.round(X_train.std(axis=0), 4))

    # Convert features to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    # Convert labels to column tensors
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
    y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

    # Display tensor information
    print("\nTensor Check:")
    print("Training features:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Feature data type:", X_train.dtype)
    print("Label data type:", y_train.dtype)

    return X_train, X_val, X_test, y_train, y_val, y_test


# MLP ARCHITECTURE

class MLP(nn.Module):

    def __init__(self, n_features):

        # Initialise parent class
        super().__init__()

        # Define network layers
        self.network = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, X):

        # Return raw logits
        return self.network(X)

    def predict_proba(self, X):

        # Convert logits into probabilities
        self.eval()

        with torch.no_grad():
            return torch.sigmoid(self.forward(X))

    def predict(self, X, threshold=0.5):

        # Convert probabilities into classes
        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).int()


# LOSS FUNCTION AND OPTIMISER

def setup_training(model, learning_rate=0.01):

    # Define binary classification loss
    criterion = nn.BCEWithLogitsLoss()

    # Initialise Adam optimiser
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    return criterion, optimiser



# MODEL TRAINING

def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    criterion,
    optimiser,
    epochs=200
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

        # Clear previous gradients
        optimiser.zero_grad()

        # Forward pass
        logits = model(X_train)

        # Calculate loss
        loss = criterion(logits, y_train)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimiser.step()

        # Enable evaluation mode
        model.eval()

        # Calculate updated losses
        with torch.no_grad():

            train_loss = criterion(
                model(X_train), y_train
            ).item()

            val_loss = criterion(
                model(X_val), y_val
            ).item()

        # Record losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save best model parameters
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(model.state_dict())

        # Display training progress
        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

    # Restore best model parameters
    model.load_state_dict(best_weights)

    # Display best epoch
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
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("MLP - Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    # Save figure
    plt.tight_layout()
    plt.savefig("Results/mlp_loss_curve.png", dpi=300)
    plt.close()

    print("\nLoss curve saved.")


# TEST SET EVALUATION

def evaluate_model(model, X_test, y_test, criterion, threshold=0.5):

    # Enable evaluation mode
    model.eval()

    # Calculate test loss
    with torch.no_grad():
        test_loss = criterion(model(X_test), y_test).item()

    # Generate probabilities and predictions
    probabilities = model.predict_proba(X_test).numpy().ravel()
    predictions = model.predict(X_test, threshold).numpy().ravel()

    # Convert labels to NumPy
    actual = y_test.numpy().ravel()

    # Calculate evaluation metrics
    accuracy = accuracy_score(actual, predictions)
    precision = precision_score(actual, predictions, zero_division=0)
    recall = recall_score(actual, predictions, zero_division=0)
    f1 = f1_score(actual, predictions, zero_division=0)
    roc_auc = roc_auc_score(actual, probabilities)

    # Calculate majority baseline
    baseline = np.mean(actual == 0)

    # Display evaluation results
    print("\nTest Set Evaluation:")
    print(f"Classification threshold: {threshold:.2f}")
    print(f"Baseline accuracy: {baseline:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Test loss: {test_loss:.6f}")

    # Calculate confusion matrix
    cm = confusion_matrix(actual, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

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
        display_labels=["No Fault", "Fault"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title("MLP - Mechanical Fault Confusion Matrix")

    # Save figure
    plt.tight_layout()
    plt.savefig("Results/mlp_confusion_matrix.png", dpi=300)
    plt.close()

    print("\nConfusion matrix saved.")

# MAIN PROGRAM

if __name__ == "__main__":

    # Set PyTorch random seed
    torch.manual_seed(42)

    # Generate synthetic dataset
    X, y = generate_data()

    # Display dataset dimensions
    print("Feature matrix shape:", X.shape)
    print("Target array shape:", y.shape)

    print("\nFirst five vehicles:")
    print(np.round(X[:5], 2))

    print("\nFirst five fault outcomes:")
    print(y[:5])

    # Display class distribution
    print("\nDataset Summary:")
    print("Vehicles without faults:", np.sum(y == 0))
    print("Vehicles with faults:", np.sum(y == 1))
    print(f"Fault rate: {np.mean(y):.2%}")

    # Explore dataset
    explore_data(X, y)

    # Preprocess dataset
    X_train, X_val, X_test, y_train, y_val, y_test = (
        preprocess_data(X, y)
    )

    # Initialise neural network
    model = MLP(n_features=X_train.shape[1])

    # Display model architecture
    print("\nModel Architecture:")
    print(model)

    # Count trainable parameters
    total_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_parameters)

    # Test initial forward pass
    with torch.no_grad():
        initial_logits = model(X_train[:5])

    print("\nInitial Logits:")
    print(initial_logits)

    # Display initial probabilities
    print("\nInitial Fault Probabilities:")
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
    model.eval()

    with torch.no_grad():

        initial_train_loss = criterion(
            model(X_train), y_train
        ).item()

        initial_val_loss = criterion(
            model(X_val), y_val
        ).item()

    print("\nInitial Binary Cross-Entropy:")
    print(f"Training loss: {initial_train_loss:.6f}")
    print(f"Validation loss: {initial_val_loss:.6f}")

    # Train neural network
    print("\nTraining MLP Model:")

    train_losses, val_losses, best_epoch = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        criterion,
        optimiser,
        epochs=200
    )

    # Display final epoch losses
    print("\nFinal Epoch Binary Cross-Entropy:")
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
    evaluate_model(model, X_test, y_test, criterion)



# VIVA NOTES

# Model purpose:
# Predicts whether a vehicle has a mechanical fault.

# Dataset:
# 2000 synthetic vehicles with five input features.
# 1350 vehicles without faults and 650 with faults.
# Includes nonlinear relationships and feature interactions.

# Preprocessing:
# 70% training, 15% validation and 15% testing.
# Stratification maintains similar class proportions.
# Standardisation uses training data statistics only.
# Features and labels are converted into PyTorch tensors.

# Architecture:
# Five inputs, two hidden layers and one output.
# Hidden layers contain 16 and 8 neurons.
# ReLU allows the network to learn nonlinear relationships.
# The model contains 241 trainable parameters.

# Loss function:
# BCEWithLogitsLoss combines sigmoid and binary cross-entropy.
# The output layer returns raw logits.

# Optimisation:
# Adam updates weights and biases.
# Learning rate is 0.01.
# Full-batch training runs for 200 epochs.
# Backpropagation calculates gradients automatically.

# Overfitting:
# Training loss decreased while validation loss increased.
# Best validation loss occurred at epoch 54.
# Checkpointing restores the best model parameters.
# Test data is not used to select the best epoch.

# Convergence:
# Selected training loss: 0.421057.
# Selected validation loss: 0.520894.
# Training loss reduction: 41.32%.
# Validation loss reduction: 27.53%.

# Evaluation:
# Baseline accuracy: 67.67%.
# Test accuracy: 77.67%.
# Precision: 70.27%.
# Recall: 53.61%.
# F1-score: 0.6082.
# ROC-AUC: 0.8154.
# Test loss: 0.476492.

# Confusion matrix:
# True negatives: 181.
# False positives: 22.
# False negatives: 45.
# True positives: 52.

# Limitations:
# The model misses 45 out of 97 mechanical faults.
# Synthetic data does not represent actual vehicle behaviour.
# Regularisation and threshold selection could improve results.
# Real diagnostic data is needed for practical use.