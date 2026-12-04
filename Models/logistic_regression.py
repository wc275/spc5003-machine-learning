"""
SPC5003 Machine Learning - Model 2: Logistic Regression

Predicts MOT failure using synthetic vehicle data.
"""

import numpy as np
import matplotlib.pyplot as plt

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



#  SYNTHETIC DATA GENERATION

def generate_data(n_samples=1000, seed=42):
    """Generate synthetic vehicle features and MOT outcomes."""

    # Set random seed for reproducibility
    rng = np.random.default_rng(seed)

    # Generate vehicle features
    age = rng.integers(1, 21, n_samples)
    mileage = rng.uniform(5000, 150000, n_samples)
    months_since_service = rng.integers(1, 37, n_samples)
    tyre_depth = rng.uniform(1, 8, n_samples)

    # Calculate a synthetic MOT failure risk score
    risk_score = (
        -4.0
        + 0.15 * age
        + 0.00002 * mileage
        + 0.08 * months_since_service
        - 0.6 * tyre_depth
    )

    # Convert risk scores into failure probabilities
    probabilities = 1 / (1 + np.exp(-risk_score))

    # Generate binary MOT outcomes from the probabilities
    y = rng.binomial(1, probabilities)

    # Combine features into a single matrix
    X = np.column_stack((
        age,
        mileage,
        months_since_service,
        tyre_depth
    ))

    return X, y


# DATA EXPLORATION

def explore_data(X, y):
    """Compare vehicle features by MOT outcome."""

    feature_names = [
        "Vehicle Age (years)",
        "Mileage (miles)",
        "Months Since Service",
        "Tyre Tread Depth (mm)"
    ]

    # Separate vehicles by outcome
    passed = X[y == 0]
    failed = X[y == 1]

    # Compare average feature values
    print("\nFeature Comparison:")

    for i, name in enumerate(feature_names):
        print(f"\n{name}:")
        print(f"  Pass mean: {passed[:, i].mean():.2f}")
        print(f"  Fail mean: {failed[:, i].mean():.2f}")

    # Create feature distribution plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for i, ax in enumerate(axes.flat):

        ax.hist(
            passed[:, i],
            bins=20,
            alpha=0.6,
            color="green",
            label="MOT Pass",
            density=True
        )

        ax.hist(
            failed[:, i],
            bins=20,
            alpha=0.6,
            color="red",
            label="MOT Fail",
            density=True
        )

        ax.set_xlabel(feature_names[i])
        ax.set_ylabel("Density")
        ax.set_title(feature_names[i])
        ax.legend()
        ax.grid(alpha=0.2)

    # Improve mileage axis readability
    axes[0, 1].set_xticks(np.arange(0, 150001, 30000))

    # Save exploration figure
    fig.suptitle("Vehicle Features by MOT Outcome")
    plt.tight_layout()
    plt.savefig("Results/logistic_data_exploration.png", dpi=300)
    plt.close()

    print("\nData exploration figure saved.")


# LOGISTIC REGRESSION MODEL


class LogisticRegression:
    """Binary classification model implemented from scratch."""

    def __init__(self, n_features):

        # Initialise model parameters
        self.weights = np.zeros(n_features)
        self.bias = 0.0

    def sigmoid(self, z):
        """Convert scores into probabilities."""

        # Prevent numerical overflow
        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        """Predict MOT failure probabilities."""

        z = X @ self.weights + self.bias

        return self.sigmoid(z)

    def predict(self, X, threshold=0.5):
        """Convert probabilities into binary predictions."""

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)
        
    # BINARY CROSS-ENTROPY LOSS

    def compute_loss(self, y, probabilities):
        """Calculate binary cross-entropy loss."""

        # Prevent log(0)
        probabilities = np.clip(probabilities, 1e-15, 1 - 1e-15)

        # Calculate average binary cross-entropy
        loss = -np.mean(
            y * np.log(probabilities)
            + (1 - y) * np.log(1 - probabilities)
        )

        return loss

    # GRADIENT DESCENT TRAINING

    def fit(self, X_train, y_train, X_val, y_val,
            learning_rate=0.1, epochs=1000):
        """Train the model using gradient descent."""

        n_samples = X_train.shape[0]

        train_losses = []
        val_losses = []

        for epoch in range(epochs):

            # Calculate training predictions
            probabilities = self.predict_proba(X_train)

            # Calculate prediction errors
            errors = probabilities - y_train

            # Calculate gradients
            dw = (X_train.T @ errors) / n_samples
            db = np.mean(errors)

            # Update model parameters
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db

            # Calculate updated probabilities
            train_probs = self.predict_proba(X_train)
            val_probs = self.predict_proba(X_val)

            # Record training and validation losses
            train_loss = self.compute_loss(y_train, train_probs)
            val_loss = self.compute_loss(y_val, val_probs)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Display progress every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f}"
                )

        return train_losses, val_losses

# MODEL EVALUATION

def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Evaluate classification performance on unseen data."""

    # Generate test predictions
    probabilities = model.predict_proba(X_test)
    predictions = model.predict(X_test, threshold)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)
    test_loss = model.compute_loss(y_test, probabilities)

    # Calculate majority-class baseline
    baseline_accuracy = np.mean(y_test == 0)

    # Display evaluation results
    print("\nTest Set Evaluation:")
    print(f"Classification threshold: {threshold:.2f}")
    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Test loss: {test_loss:.6f}")

    # Calculate confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Display classification counts
    print("\nConfusion Matrix:")
    print(cm)
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    # Visualise confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["MOT Pass", "MOT Fail"]
    )

    display.plot(ax=ax, cmap="Blues", colorbar=False)

    # Save evaluation figure
    plt.title("Logistic Regression - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "Results/logistic_confusion_matrix.png",
        dpi=300
    )
    plt.close()

    print("\nConfusion matrix saved.")


# MAIN PROGRAM

if __name__ == "__main__":

    # Generate synthetic vehicles
    X, y = generate_data()

    # Verify dataset dimensions
    print("Feature matrix shape:", X.shape)
    print("Target array shape:", y.shape)

    # Inspect the first five vehicles
    print("\nFirst five vehicles:")
    print(np.round(X[:5], 2))

    # Inspect their MOT outcomes
    print("\nFirst five MOT outcomes:")
    print(y[:5])

    # Display class distribution
    print("\nDataset Summary:")
    print("MOT passes:", np.sum(y == 0))
    print("MOT failures:", np.sum(y == 1))
    print(f"Failure rate: {np.mean(y):.2%}")

    # Explore feature distributions
    explore_data(X, y)

    # Split and standardise data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = (
        prepare_data(X, y, stratify=True)
    )

    # Verify dataset sizes
    print("\nDataset Splits:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Verify class proportions
    print("\nFailure Rates:")
    print(f"Training: {np.mean(y_train):.2%}")
    print(f"Validation: {np.mean(y_val):.2%}")
    print(f"Testing: {np.mean(y_test):.2%}")

    # Verify standardisation
    print("\nStandardisation Check:")
    print("Training means:", np.round(X_train.mean(axis=0), 4))
    print("Training stds:", np.round(X_train.std(axis=0), 4))

    # Initialise Logistic Regression model
    model = LogisticRegression(n_features=X_train.shape[1])

    # Inspect initial parameters
    print("\nInitial Model Parameters:")
    print("Weights:", model.weights)
    print("Bias:", model.bias)

    # Test initial predictions
    print("\nInitial Failure Probabilities:")
    print(model.predict_proba(X_train[:5]))

    print("\nInitial Predictions:")
    print(model.predict(X_train[:5]))

    # Calculate initial losses
    train_probabilities = model.predict_proba(X_train)
    val_probabilities = model.predict_proba(X_val)

    initial_train_loss = model.compute_loss(
        y_train, train_probabilities
    )

    initial_val_loss = model.compute_loss(
        y_val, val_probabilities
    )

    # Display initial losses
    print("\nInitial Binary Cross-Entropy:")
    print(f"Training loss: {initial_train_loss:.6f}")
    print(f"Validation loss: {initial_val_loss:.6f}")

    # Train the model
    print("\nTraining Logistic Regression Model:")

    train_losses, val_losses = model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        learning_rate=0.1,
        epochs=1000
    )

    # Display learned parameters
    print("\nFinal Model Parameters:")
    print("Weights:", model.weights)
    print("Bias:", model.bias)

    # Display final losses
    print("\nFinal Binary Cross-Entropy:")
    print(f"Training loss: {train_losses[-1]:.6f}")
    print(f"Validation loss: {val_losses[-1]:.6f}")

    # Plot training and validation losses
    plot_loss(
        train_losses,
        val_losses,
        "Logistic Regression - Training and Validation Loss",
        "Results/logistic_loss_curve.png"
    )

    print("\nLoss curve saved.")

    # Evaluate the trained model
    evaluate_model(model, X_test, y_test)



# VIVA REVISION NOTES


# MODEL PURPOSE
# Predicts whether a vehicle will pass or fail its MOT.
# Binary classification: 0 = pass, 1 = fail.

# DATASET
# 1,000 synthetic vehicles with four input features.
# 800 passes and 200 failures.
# Random seed ensures reproducibility.

# PREPROCESSING
# Stratified splitting preserves class proportions.
# Training: 70%, validation: 15%, testing: 15%.
# Standardisation puts features on comparable scales.
# Scaler fitted only on training data prevents leakage.

# MODEL ARCHITECTURE
# Four weights and one bias.
# Weighted sum: z = Xw + b.
# Sigmoid converts scores into probabilities.
# Threshold of 0.5 converts probabilities into classes.

# COST FUNCTION
# Binary cross-entropy measures probability errors.
# Confident incorrect predictions receive higher loss.
# Clipping prevents calculating log(0).

# GRADIENT DESCENT
# Errors = predicted probabilities - actual labels.
# dw = X.T @ errors / n_samples.
# db = mean(errors).
# Parameters updated in the negative gradient direction.
# Learning rate = 0.1, epochs = 1000.

# CONVERGENCE
# Initial loss: 0.693147.
# Final training loss: 0.364316.
# Final validation loss: 0.359483.
# Loss curves flatten with no obvious overfitting.

# EVALUATION
# Accuracy: 84%, compared with an 80% baseline.
# Precision: 65%, recall: 43.33%.
# F1-score: 0.5200, ROC-AUC: 0.8806.
# TN = 113, FP = 7, FN = 17, TP = 13.

# LEARNED RELATIONSHIPS
# Age, mileage and months since service: positive weights.
# Tyre tread depth: negative weight.
# Tyre tread depth has the largest absolute weight.

# LIMITATIONS AND IMPROVEMENTS
# Class imbalance makes accuracy alone misleading.
# The model misses 17 of 30 actual failures.
# Lower thresholds may improve recall.
# Threshold selection should use validation data.
# Class weighting could also improve minority detection.
# Synthetic data limits real-world generalisation.