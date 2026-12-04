"""
SPC5003 Machine Learning - Utility Functions

Reusable functions for data preparation and model evaluation.
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt



# DATA SPLITTING AND STANDARDISATION

def prepare_data(X, y, seed=42, stratify=False):
    """Split data into 70% training, 15% validation and 15% testing."""

    # Separate training data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=seed,
        stratify=y if stratify else None
    )

    # Split validation and test data
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp if stratify else None
    )

    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    # Scale validation and test data
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler

# TRAINING AND VALIDATION LOSS VISUALISATION

def plot_loss(train_losses, val_losses, title, save_path):
    """Plot and save training and validation loss curves."""

    # Create epoch numbers for the horizontal axis
    epochs = range(1, len(train_losses) + 1)

    # Plot training and validation losses
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    # Add labels and use a logarithmic loss scale
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)

    # Save the convergence graph
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()