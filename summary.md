# Machine Learning Models – Results and Evaluation

## Model 1 – Linear Regression: Vehicle Price Prediction

### Dataset

The purpose of this model was to predict vehicle prices using three input features: vehicle age in years, mileage in miles and engine size in litres.

I generated a synthetic dataset containing 1,000 vehicles using a linear pricing formula with added random noise. The dataset was divided into 700 training samples, 150 validation samples and 150 testing samples. The input features were standardised using the training dataset statistics.

### Model and Training

The linear regression model was implemented using NumPy within a Python class. Mean Squared Error (MSE) was used as the cost function, and gradient descent was used to update the weights and bias.

The model was trained for 1,000 epochs using a learning rate of 0.01.

### Results

| Metric | Result |
|---|---:|
| Initial training MSE | 392,081,781.07 |
| Final training MSE | 2,186,386.78 |
| Final validation MSE | 2,202,920.49 |
| Test MSE | 2,161,823.29 |
| Test RMSE | £1,470.31 |
| Test R² | 0.9207 |
| Training loss reduction | 99.44% |

### Convergence

The training and validation losses decreased rapidly during the first 200 epochs and became approximately stable after 300 epochs. Both curves remained close throughout training, suggesting that the model generalised well to unseen samples from the same synthetic distribution without obvious overfitting.

![Training and validation loss](Results/linear_loss_curve.png)

### Model Evaluation

The model achieved a test R² score of 0.9207, meaning that it explained approximately 92.07% of the variation in vehicle prices within the test dataset.

The test RMSE was £1,470.31, which was close to the standard deviation of the random noise introduced during data generation.

The learned coefficients were also close to the original coefficients used to generate the synthetic prices.

| Feature | Original coefficient | Learned coefficient |
|---|---:|---:|
| Vehicle age | -700.00 | -698.52 |
| Mileage | -0.0600 | -0.0595 |
| Engine size | 3,000.00 | 2,995.48 |
| Intercept | 25,000.00 | 24,987.18 |

The actual versus predicted prices graph shows that most predictions were close to the perfect prediction line.

![Actual versus predicted prices](Results/linear_test_predictions.png)

### Suitability and Limitations

Linear regression was suitable for this dataset because the relationship between the input features and vehicle prices was designed to be linear.

However, real-world vehicle prices are influenced by additional factors such as manufacturer, model, condition, service history and market demand. These relationships may also be nonlinear.

Future improvements could include additional input features, real-world vehicle data and comparisons with more complex regression models.