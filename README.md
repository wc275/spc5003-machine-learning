
# SPC5003 - Machine Learning

## Project Overview

This repository contains my Semester A coursework for the
SPC5003 Machine Learning module at Queen Mary University
of London.

The repository includes my completed tutorial notebooks
and four independently developed machine learning models.

I decided to use an automotive theme across my four models
because of my personal interest in cars. Each model solves
a different problem using synthetic data that I generated
specifically for the task.

## Repository Structure

```text
spc5003-machine-learning/
|
|-- Tutorials/
|   |-- Tutorial notebooks (Weeks 1-3 and 5-10)
|   |-- data.csv
|
|-- Models/
|   |-- linear_regression.py
|   |-- logistic_regression.py
|   |-- mlp.py
|   |-- cnn.py
|   |-- utils.py
|
|-- Results/
|   |-- Data exploration figures
|   |-- Training and validation loss curves
|   |-- Test prediction figures
|   |-- Confusion matrices
|
|-- README.md
|-- requirements.txt
|-- summary.md
|-- .gitignore
```

## Environment and Dependencies

I developed and tested this coursework using:

- Python 3.13.9
- Visual Studio Code
- Windows PowerShell
- Jupyter Notebook
- Git and GitHub

The main Python libraries used are:

| Library | Version | Purpose |
|---|---|---|
| NumPy | 2.5.5 | Numerical calculations and synthetic data |
| Pandas | 3.1.1 | Data handling |
| Matplotlib | 3.11.2 | Data visualisation |
| Scikit-learn | 1.9.1 | Preprocessing and evaluation |
| PyTorch | 2.15.0 | Neural network development |
| Jupyter | 1.1.1 | Tutorial notebooks |

The full list of dependencies is provided in
`requirements.txt`.

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/wc275/spc5003-machine-learning.git
cd spc5003-machine-learning
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install the dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Check the dependencies

```powershell
python -m pip check
```

All four models were developed to run on a CPU, so a
dedicated GPU is not required.

## Running the Tutorial Notebooks

The `Tutorials` folder contains my completed notebooks
from Weeks 1, 2, 3, 5, 6, 7, 8, 9 and 10.

Week 4 did not contain a separate tutorial notebook.

To run the notebooks in Visual Studio Code:

1. Open the repository in VS Code.
2. Install the Python and Jupyter extensions if required.
3. Open a notebook from the Tutorials folder.
4. Select the Python interpreter from the .venv environment.
5. Restart the kernel and select Run All.

The notebooks contain exercises, code outputs, comments
and explanations of the machine learning concepts covered
throughout the module.

## Running the Machine Learning Models

All four models can be run independently from the root
directory of the repository.

The synthetic datasets are generated automatically when
each script is executed, so no external datasets are
required for the four models.

### Model 1 - Linear Regression

```powershell
python .\Models\linear_regression.py
```

This model predicts vehicle prices using three features:

- Vehicle age
- Mileage
- Engine size

I generated 1,000 synthetic vehicles and implemented
linear regression using NumPy.

The model uses Mean Squared Error as its cost function
and gradient descent to optimise its weights and bias.

The final model achieved an R-squared score of 0.9207
and a test RMSE of £1,470.31.

### Model 2 - Logistic Regression

```powershell
python .\Models\logistic_regression.py
```

This model predicts whether a vehicle will pass or fail
its MOT using four features:

- Vehicle age
- Mileage
- Months since last service
- Tyre tread depth

I generated 1,000 synthetic vehicles and implemented
logistic regression using NumPy.

The model uses a sigmoid activation function, Binary
Cross-Entropy loss and gradient descent.

The final model achieved a test accuracy of 84.00%
and a ROC-AUC score of 0.8806.

### Model 3 - Multi-layer Perceptron

```powershell
python .\Models\mlp.py
```

This model predicts whether a vehicle has a mechanical
fault using five features:

- Engine temperature
- Mileage
- Months since last service
- Engine oil level
- Engine vibration

I generated 2,000 synthetic vehicles with nonlinear
relationships and interactions between the features.

The neural network was developed using PyTorch with
two hidden layers containing 16 and 8 neurons.

The model uses ReLU activation functions,
BCEWithLogitsLoss and the Adam optimiser.

The model was trained for 200 epochs, with the best
checkpoint selected using validation loss at epoch 54.

The final model achieved a test accuracy of 77.67%
and a ROC-AUC score of 0.8154.

### Model 4 - Convolutional Neural Network

```powershell
python .\Models\cnn.py
```

This model classifies tyre tread images as either
normal or defective.

I generated 2,000 synthetic grayscale images with
a resolution of 32 x 32 pixels.

The CNN contains two convolutional layers with 16
and 32 filters, ReLU activation functions, max pooling,
fully connected layers and dropout.

The model uses CrossEntropyLoss and the Adam optimiser.

It was trained for 30 epochs using mini-batches of
32 images. The best checkpoint was selected at epoch 21.

The final model achieved a test accuracy of 99.67%,
correctly classifying 299 out of 300 test images.

## Shared Utility Functions

The `Models/utils.py` file contains reusable functions
for data preprocessing and plotting loss curves.

These functions help reduce repeated code and maintain
a consistent approach across the applicable models.

For the numerical datasets, standardisation is fitted
using only the training data to prevent data leakage.

## Results Summary

| Model | Task | Main Test Result |
|---|---|---|
| Linear Regression | Vehicle price prediction | R² = 0.9207 |
| Logistic Regression | MOT failure prediction | Accuracy = 84.00% |
| MLP | Mechanical fault prediction | Accuracy = 77.67% |
| CNN | Tyre tread defect classification | Accuracy = 99.67% |

Each model uses a 70% training, 15% validation and
15% testing split.

Stratified splitting is used for the classification
models to maintain similar class proportions.

The models are evaluated using unseen test data.
For the neural networks, model checkpoints are selected
using validation loss rather than test performance.

A more detailed discussion of the results, convergence,
evaluation metrics and limitations can be found in
[summary.md](summary.md).

## Generated Figures

All figures are automatically saved to the `Results`
folder when the model scripts are executed.

### Linear Regression

- [Data exploration](Results/linear_data_exploration.png)
- [Loss curve](Results/linear_loss_curve.png)
- [Test predictions](Results/linear_test_predictions.png)

### Logistic Regression

- [Data exploration](Results/logistic_data_exploration.png)
- [Loss curve](Results/logistic_loss_curve.png)
- [Confusion matrix](Results/logistic_confusion_matrix.png)

### Multi-layer Perceptron

- [Data exploration](Results/mlp_data_exploration.png)
- [Loss curve](Results/mlp_loss_curve.png)
- [Confusion matrix](Results/mlp_confusion_matrix.png)

### Convolutional Neural Network

- [Data exploration](Results/cnn_data_exploration.png)
- [Loss curve](Results/cnn_loss_curve.png)
- [Confusion matrix](Results/cnn_confusion_matrix.png)

## Reproducibility

Fixed random seeds are used throughout the models to
make the synthetic data generation, dataset splitting
and model initialisation reproducible.

Each script contains comments explaining the main
sections of the machine learning pipeline, including
data generation, preprocessing, model development,
training and evaluation.

The models were tested individually in the same Python
virtual environment. Minor differences in results may
occur when using different hardware or library versions.

## Limitations

All four models were trained using synthetic data.

Although the results demonstrate that the models can
learn the relationships and patterns within their
respective datasets, this does not guarantee that they
would achieve the same performance on real vehicle data.

Further development would require real-world datasets,
additional features and more extensive testing.

## Conclusion

Throughout this coursework, I developed my understanding
of machine learning by implementing four different models,
starting with linear regression and progressing towards
more complex neural networks.

Using an automotive theme allowed me to apply the concepts
covered throughout the module to an area that I am
personally interested in.

I also developed my understanding of data preprocessing,
gradient descent, backpropagation, model convergence,
overfitting and the importance of evaluating models on
unseen data.
