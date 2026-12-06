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



---

## Model 2 – Logistic Regression: MOT Failure Prediction

### Dataset

For my second model, I decided to predict whether a vehicle would pass or fail its MOT. I chose this because I wanted to continue with the car theme from my Linear Regression model.

I generated 1,000 synthetic vehicles using four features:

- Vehicle age (years)
- Mileage (miles)
- Months since last service
- Tyre tread depth (mm)

The target variable is either 0 for a pass or 1 for a fail. Out of the 1,000 vehicles, 800 passed and 200 failed.

I split the dataset into 700 training samples, 150 validation samples and 150 testing samples. I used stratified splitting to make sure each dataset had the same failure rate of 20%.

I also standardised the features as they have very different scales. The scaler was fitted on the training data only to prevent data leakage.

### Model and Training

I built the Logistic Regression model from scratch using NumPy. I used the sigmoid function to convert the weighted sum of the features into a probability between 0 and 1.

I used binary cross-entropy as my cost function because this is a binary classification problem. Gradient descent was then used to update the weights and bias over 1,000 epochs with a learning rate of 0.1.

I used a classification threshold of 0.5 to decide whether the predicted outcome was a pass or fail.

### Results

| Metric | Result |
|---|---:|
| Initial training loss | 0.693147 |
| Final training loss | 0.364316 |
| Final validation loss | 0.359483 |
| Test loss | 0.329173 |
| Baseline accuracy | 80.00% |
| Test accuracy | 84.00% |
| Precision | 65.00% |
| Recall | 43.33% |
| F1-score | 0.5200 |
| ROC-AUC | 0.8806 |

### Convergence

The training loss started at 0.693147 and decreased to 0.364316, which is a reduction of around 47.44%.

Looking at the graph, most of the improvement happened within the first 200 epochs. After this, both losses continued to decrease but at a much slower rate until they eventually started to flatten.

The training and validation curves stayed close to each other throughout training. This suggests that the model was learning well without any obvious signs of overfitting.

![Training and validation loss](Results/logistic_loss_curve.png)

### Model Evaluation

My model achieved a test accuracy of 84%, which is higher than the baseline accuracy of 80%. However, because most vehicles in my dataset passed their MOT, accuracy alone does not give a full picture of how well the model performed.

The confusion matrix shows the following results:

- True negatives: 113
- False positives: 7
- False negatives: 17
- True positives: 13

![Test confusion matrix](Results/logistic_confusion_matrix.png)

Although the overall accuracy was fairly good, the model only correctly identified 13 out of the 30 vehicles that failed their MOT. This resulted in a recall of 43.33%, which I think is the main weakness of my model.

On the other hand, the ROC-AUC score of 0.8806 shows that the model was reasonably good at distinguishing between vehicles that passed and failed.

The model also learned the following weights for the standardised features:

| Feature | Weight |
|---|---:|
| Vehicle age | 0.8904 |
| Mileage | 0.8175 |
| Months since service | 0.5806 |
| Tyre tread depth | -1.0496 |

These results were what I expected. Older vehicles, vehicles with higher mileage and vehicles that had not been serviced recently were more likely to fail according to the model.

Tyre tread depth had a negative weight, meaning that vehicles with more tyre tread were less likely to fail. This matches how I originally generated the synthetic data.

### Suitability and Limitations

I think Logistic Regression was a suitable choice for this task because there are only two possible outcomes.

One improvement I would make is to experiment with a lower classification threshold using the validation dataset. This could help the model identify more MOT failures, although it may also increase the number of false positives.

Another improvement would be to experiment with class weighting to account for the difference between the number of passes and failures.

Logistic Regression is also limited by its assumption that the features have a linear relationship with the log-odds of failure.

In a real MOT test, there would be many other factors to consider, such as the condition of the brakes, suspension and lights.

Overall, I am satisfied that the model has successfully learned from the synthetic data and converged during training. However, I would need real vehicle data and further testing before being able to use this model for actual MOT predictions.


## Model 3 – Multi-layer Perceptron: Vehicle Mechanical Fault Prediction

### Dataset

For my third model, I decided to predict whether a vehicle has a mechanical fault using a Multi-layer Perceptron. I wanted to continue with the car theme but make the relationships between the features more complex than in my previous two models.

I generated a synthetic dataset containing 2,000 vehicles with five input features:

- Engine temperature
- Mileage
- Months since the last service
- Engine oil level
- Engine vibration

The target variable was binary, where 0 represents no mechanical fault and 1 represents a mechanical fault.

The dataset contained 1,350 vehicles without faults and 650 vehicles with faults, giving an overall fault rate of 32.5%.

I included nonlinear relationships and interactions between features when generating the data. For example, a high engine temperature combined with a low oil level increases the probability of a mechanical fault.

### Model and Training

I split the dataset into 1,400 training samples, 300 validation samples and 300 test samples. I used stratification to maintain similar fault rates across all three datasets.

I standardised the features using the training data before converting them into PyTorch tensors.

My neural network consisted of five input features, two hidden layers containing 16 and 8 neurons, and one output neuron. I used ReLU activation functions between the layers, giving the model the ability to learn nonlinear relationships.

The model contained 241 trainable parameters. I used BCEWithLogitsLoss as my loss function and Adam as my optimiser, with a learning rate of 0.01 over 200 epochs.

### Results

| Metric | Result |
|---|---:|
| Baseline accuracy | 67.67% |
| Test accuracy | 77.67% |
| Precision | 70.27% |
| Recall | 53.61% |
| F1-score | 0.6082 |
| ROC-AUC | 0.8154 |
| Test loss | 0.476492 |
| Best epoch | 54 |

### Convergence

Initially, my training loss was 0.717541 and my validation loss was 0.718774. Both losses decreased during the earlier stages of training, showing that the model was learning from the data.

However, I noticed that the validation loss started increasing while the training loss continued decreasing. This suggested that the model was beginning to overfit the training data.

To address this, I implemented model checkpointing, which saved the parameters whenever the validation loss improved.

The best validation loss was achieved at epoch 54. At this point, the training loss was 0.421057 and the validation loss was 0.520894.

I restored the parameters from epoch 54 rather than using the parameters from epoch 200, where the validation loss had increased to 0.565415.

The selected model achieved a training loss reduction of 41.32% and a validation loss reduction of 27.53%.

![Training and validation loss](Results/mlp_loss_curve.png)

### Model Evaluation

The model achieved a test accuracy of 77.67%, which was 10 percentage points higher than the majority-class baseline.

Out of the 300 test vehicles, the model correctly classified 233 vehicles and incorrectly classified 67.

The confusion matrix showed:

- 181 correctly predicted vehicles without faults.
- 52 correctly predicted vehicles with faults.
- 22 vehicles incorrectly predicted to have faults.
- 45 mechanical faults that the model failed to detect.

![Mechanical fault confusion matrix](Results/mlp_confusion_matrix.png)

Although I was satisfied with the overall accuracy, I noticed that the recall was only 53.61%. This means that the model missed a considerable number of mechanical faults, which would be a concern in a real-world situation.

The ROC-AUC score of 0.8154 suggests that the model has a good ability to distinguish between vehicles with and without faults across different classification thresholds.

### Suitability and Limitations

I chose an MLP because the dataset contains nonlinear relationships and interactions between multiple features. The hidden layers and ReLU activation functions allow the model to learn more complex relationships.

One limitation was overfitting, which I addressed by restoring the model parameters from the epoch with the lowest validation loss.

Another limitation was the number of mechanical faults that the model failed to detect. In the future, I could investigate class weighting, regularisation or a lower classification threshold selected using validation data to improve recall.

I would also like to compare the MLP against a simpler logistic regression model using the same dataset to see whether the additional complexity improves performance.

Finally, the dataset was synthetically generated, meaning that the results do not necessarily represent real vehicle behaviour. Real vehicle diagnostic data would be required before the model could be considered for practical use.

Overall, I am satisfied with the model's performance and particularly with how I was able to identify and address overfitting during training.

## Model 4 – Convolutional Neural Network: Tyre Tread Defect Classification

### Dataset

For my final model, I decided to continue with the car theme by creating a CNN that can classify tyre tread images as either normal or defective. Unlike my previous models, this model uses images rather than individual numerical features.

I generated 2,000 synthetic grayscale images, each with a resolution of 32 × 32 pixels. Half of the images represented normal tyres and the other half represented defective tyres.

To introduce variation into the dataset, I randomised the brightness, groove spacing and groove width, as well as adding Gaussian noise. For the defective tyres, I generated irregular cracks with different positions and lengths.

The dataset was split into 1,400 training images, 300 validation images and 300 testing images. I used stratified splitting to maintain an equal class distribution across all three sets.

The pixel values were already between 0 and 1, so standardisation was not required. I converted the images into PyTorch tensors and added a channel dimension to make them suitable for the CNN.

![Synthetic tyre tread examples](Results/cnn_data_exploration.png)

### Model and Training

I built the CNN using PyTorch with two convolutional layers containing 16 and 32 filters. Both convolutional layers were followed by ReLU activation functions and max pooling.

The extracted features were then flattened and passed through a fully connected layer containing 64 neurons, followed by an output layer containing two neurons for the two classes.

I also included dropout with a rate of 0.3 to help reduce overfitting. In total, the model contained 136,066 trainable parameters.

I used CrossEntropyLoss as my cost function and Adam as my optimiser, with a learning rate of 0.001. Unlike my MLP, which used full-batch training, I trained this model using mini-batches of 32 images over 30 epochs.

### Results

| Metric | Result |
|---|---:|
| Initial training loss | 0.693810 |
| Initial validation loss | 0.693934 |
| Best epoch | 21 |
| Selected training loss | 0.000359 |
| Selected validation loss | 0.000948 |
| Training loss reduction | 99.95% |
| Validation loss reduction | 99.86% |
| Baseline accuracy | 50.00% |
| Test accuracy | 99.67% |
| Precision | 100.00% |
| Recall | 99.33% |
| F1-score | 0.9967 |
| ROC-AUC | 1.0000 |
| Test loss | 0.006530 |

### Convergence

From looking at the loss curve, both the training and validation losses decreased significantly within the first six epochs. This showed that the model was learning to distinguish between normal and defective tread patterns.

There were some fluctuations throughout training, but the overall trend was downwards. The lowest validation loss occurred at epoch 21, where it reached 0.000948.

Following what I learned from my MLP model, I saved the parameters whenever the validation loss improved. This allowed me to restore the best-performing model rather than automatically using the model from the final epoch.

I used a logarithmic scale for the loss curve because the losses became very small during the later stages of training.

![CNN training and validation loss](Results/cnn_loss_curve.png)

### Model Evaluation

The model achieved a test accuracy of 99.67%, which was considerably higher than the baseline accuracy of 50%.

Out of the 300 test images, the model correctly classified 299 and incorrectly classified only one.

Looking at the confusion matrix, all 150 normal tyres were correctly classified. Out of the 150 defective tyres, 149 were correctly identified, while one was incorrectly classified as normal.

The model achieved a precision of 100% because none of the normal tyres were incorrectly classified as defective. However, the recall was slightly lower at 99.33% because the model missed one defect.

The ROC-AUC score was reported as 1.0000, showing that the model was able to separate the two classes extremely well based on its predicted probabilities.

![CNN confusion matrix](Results/cnn_confusion_matrix.png)

### Suitability and Limitations

I believe a CNN is suitable for this task because convolutional layers can learn spatial features within images, such as edges, grooves and irregular cracks.

Although the model achieved a very high accuracy, I think this is partly due to the simplicity of the synthetic dataset. The cracks are relatively distinctive compared to the regular tread patterns, making the two classes easier to separate.

Another limitation is that the defective images were slightly darker on average due to the added cracks. Further testing would be needed to confirm that the model is mainly learning the shape of the defects rather than relying on differences in brightness.

Real tyre images would contain more complex tread patterns, different lighting conditions, dirt, camera angles and different types of damage.

To improve this model, I would use real tyre photographs, introduce more variation into the training data and test the model on images collected under different conditions.

Overall, I am satisfied with how the CNN performed on the synthetic dataset. The results show that the model successfully learned and converged during training, but further development and testing would be required before it could be used for real tyre inspections.