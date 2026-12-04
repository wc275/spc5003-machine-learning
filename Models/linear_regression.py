"""
SPC5003 Machine Learning - Linear Regression
Project: Used Car Price Prediction

Predicts synthetic used car prices based on age, mileage
and engine size using gradient descent.
"""

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt


# Import reusable data preparation and plotting functions
from utils import prepare_data, plot_loss
from sklearn.metrics import mean_squared_error, r2_score



# SYNTHETIC DATA GENERATION


def generate_data(n_samples=1000, seed=42):
    """Generate synthetic vehicle features (X) and prices (y)."""

    # Set a fixed random seed for reproducibility
    rng = np.random.default_rng(seed)

    # Generate three vehicle features
    age = rng.integers(1, 21, n_samples)
    mileage = rng.uniform(5000, 150000, n_samples)
    engine_size = rng.uniform(1.0, 3.0, n_samples)

    # Add random price variation with a standard deviation of £1,500
    noise = rng.normal(0, 1500, n_samples)

    # Generate prices using an assumed linear relationship:
    # -£700 per year, -£0.06 per mile, +£3,000 per litre.
    # These coefficients are synthetic, not real market values.
    price = (
        25000
        - 700 * age
        - 0.06 * mileage
        + 3000 * engine_size
        + noise
    )

    # Combine features into a matrix and assign target prices
    X = np.column_stack((age, mileage, engine_size))
    y = price

    return X, y

# DATA EXPLORATION AND VISUALISATION

def explore_data(X, y):
    """Visualise the relationship between each feature and price."""

    # Define feature labels
    feature_names = [
        "Vehicle Age (Years)",
        "Mileage (Miles)",
        "Engine Size (Litres)"
    ]

    # Display summary statistics for vehicle prices
    print("\nDataset Summary:")
    print(f"Minimum price: £{np.min(y):,.2f}")
    print(f"Maximum price: £{np.max(y):,.2f}")
    print(f"Average price: £{np.mean(y):,.2f}")

    # Create three scatter plots, one for each feature
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i in range(3):
        axes[i].scatter(X[:, i], y, alpha=0.4)
        axes[i].set_xlabel(feature_names[i])
        axes[i].set_ylabel("Vehicle Price (£)")
        axes[i].set_title(f"{feature_names[i]} vs Price")
        axes[i].grid(alpha=0.3)
    
    # Reduce the number of mileage axis labels for readability
    axes[1].set_xticks(np.arange(0, 150001, 30000))
    # Save and close the figure
    plt.tight_layout()
    plt.savefig("Results/linear_data_exploration.png", dpi=150)
    plt.close()




# LINEAR REGRESSION MODEL


class LinearRegression:
    """Linear regression model implemented using NumPy."""

    def __init__(self, n_features):
        # Initialise weights and bias to zero
        self.weights = np.zeros(n_features)
        self.bias = 0.0

    def predict(self, X):
        """Calculate predicted prices using the model parameters."""

        # Multiply features by weights and add the bias
        return X @ self.weights + self.bias

    # COST FUNCTION

    def compute_loss(self, y, predictions):
        """Calculate Mean Squared Error."""

        # Calculate the average squared prediction error
        return np.mean((y - predictions) ** 2)

    # GRADIENT DESCENT

    def fit(self, X_train, y_train, X_val, y_val,
            learning_rate=0.01, epochs=1000):
        """Train the model and record training and validation loss."""

        # Store loss values for convergence plots
        train_losses = []
        val_losses = []

        n_samples = len(y_train)

        for epoch in range(epochs):

            # Generate predictions and calculate errors
            predictions = self.predict(X_train)
            errors = predictions - y_train

            # Calculate gradients of the MSE cost function
            dw = (2 / n_samples) * (X_train.T @ errors)
            db = (2 / n_samples) * np.sum(errors)

            # Update weights and bias using gradient descent
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db

            # Calculate loss after each parameter update
            train_loss = self.compute_loss(
                y_train, self.predict(X_train)
            )

            val_loss = self.compute_loss(
                y_val, self.predict(X_val)
            )

            # Record losses for later visualisation
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Display progress every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Training Loss: {train_loss:,.2f} | "
                    f"Validation Loss: {val_loss:,.2f}"
                )

        return train_losses, val_losses


# TEST SET EVALUATION


def evaluate_model(model, X_test, y_test, scaler):
    """Evaluate model performance on unseen test data."""

    # Generate predictions for the test vehicles
    predictions = model.predict(X_test)

    # Calculate regression evaluation metrics
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    # Display test performance
    print("\nTest Set Evaluation:")
    print(f"Mean Squared Error: {mse:,.2f}")
    print(f"Root Mean Squared Error: £{rmse:,.2f}")
    print(f"R-squared Score: {r2:.4f}")

    # Convert learned parameters back to original feature units
    original_weights = model.weights / scaler.scale_
    original_bias = model.bias - np.dot(
        original_weights, scaler.mean_
    )

    # Compare learned coefficients with synthetic assumptions
    print("\nLearned Coefficients (Original Units):")
    print(f"Age: £{original_weights[0]:,.2f} per year")
    print(f"Mileage: £{original_weights[1]:,.4f} per mile")
    print(f"Engine Size: £{original_weights[2]:,.2f} per litre")
    print(f"Intercept: £{original_bias:,.2f}")

    # Plot actual prices against predicted prices
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.6)

    # Add a reference line representing perfect predictions
    lower = min(y_test.min(), predictions.min())
    upper = max(y_test.max(), predictions.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect Prediction"
    )

    # Label and save the evaluation graph
    plt.xlabel("Actual Price (£)")
    plt.ylabel("Predicted Price (£)")
    plt.title("Linear Regression - Actual vs Predicted Prices")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("Results/linear_test_predictions.png", dpi=150)
    plt.close()  

# MAIN PROGRAM

# Only execute when the script is run directly
if __name__ == "__main__":

    # Generate 1,000 synthetic vehicles
    X, y = generate_data()

    # Verify dataset dimensions
    print("Feature matrix shape:", X.shape)
    print("Target array shape:", y.shape)

    # Inspect the first five vehicles and their prices
    print("First five vehicles:")
    print(X[:5])
    print("First five prices:")
    print(np.round(y[:5], 2))

    # Explore the generated dataset
    explore_data(X, y)

    # Split and standardise the dataset
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_data(X, y)

    # Verify the dataset splits
    print("\nDataset Splits:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Verify standardisation of training features
    print("\nTraining Feature Means:", np.round(X_train.mean(axis=0), 6))
    print("Training Feature Standard Deviations:", X_train.std(axis=0))

    # Initialise the model
    model = LinearRegression(n_features=X_train.shape[1])

    # Inspect the initial model parameters
    print("\nInitial Model Parameters:")
    print("Weights:", model.weights)
    print("Bias:", model.bias)

    # Generate predictions before training
    predictions = model.predict(X_train)
    print("Initial Predictions:", predictions[:5])

    # Calculate the initial training loss
    initial_loss = model.compute_loss(y_train, predictions)
    print(f"\nInitial Training Loss (MSE): {initial_loss:,.2f}")

    # Train the model using gradient descent
    print("\nTraining Model:")

    train_losses, val_losses = model.fit(
        X_train, y_train, X_val, y_val,
        learning_rate=0.01,
        epochs=1000
    )

    # Display the learned model parameters
    print("\nTrained Model Parameters:")
    print("Weights:", model.weights)
    print("Bias:", model.bias)

    # Display final training and validation losses
    print(f"\nFinal Training Loss: {train_losses[-1]:,.2f}")
    print(f"Final Validation Loss: {val_losses[-1]:,.2f}")

    # Plot and save training and validation loss curves
    plot_loss(
        train_losses,
        val_losses,
        title="Linear Regression - Training and Validation Loss",
        save_path="Results/linear_loss_curve.png"
    )

    print("\nLoss curve saved successfully.")

    # Evaluate the trained model on unseen test data
    evaluate_model(model, X_test, y_test, scaler)

    print("\nTest prediction graph saved successfully.")



# REVISION NOTES

# Purpose: Predict vehicle prices using age, mileage and engine size.
# Dataset: 1,000 synthetic vehicles with added random noise.
# Data split: 70% training, 15% validation and 15% testing.
# Standardisation: Places features on comparable scales.
# Training statistics are used to avoid data leakage.
# Model: Linear regression implemented using NumPy and a class.
# Prediction: Multiply input features by weights and add the bias.
# Cost function: MSE measures the average squared prediction error.
# Gradient descent: Updates weights and bias to minimise MSE.
# Learning rate: Controls the size of each parameter update.
# Epochs: Number of complete training iterations.
# Convergence: Loss stabilised around 300 epochs.
# Validation: Monitors performance without updating parameters.
# Testing: Evaluates the final model on unseen data.
# Results: Test R² = 0.9207 and RMSE = £1,470.31.
# Learned coefficients closely matched the synthetic pricing formula.
# Limitation: Synthetic data assumes linear relationships and
# excludes several factors affecting real-world vehicle prices.
# Improvement: Include real-world data and additional features.