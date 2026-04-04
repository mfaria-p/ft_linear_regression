# ft_linear_regression

A linear regression implementation from scratch that predicts car prices based on mileage using gradient descent optimization.

> **Part of the 42 School Advanced Core Curriculum**

## Project Overview

This project implements **univariate linear regression**: a machine learning algorithm that finds the best-fitting straight line through a dataset. In this case, we predict car prices based on their mileage (km).

The model learns two parameters:
- **θ₀ (theta0)**: The intercept (predicted price when mileage = 0)
- **θ₁ (theta1)**: The slope (how much price changes per km)

The hypothesis function is: **`estimated_price = θ₀ + θ₁ × mileage`**

## Theory: How It Works

### 1. **The Problem**
Given a dataset of cars with their mileage and price, find a line that best represents the relationship between these two variables.

### 2. **Linear Regression & The Cost Function**
Linear regression finds parameters that **minimize the cost function**, the average squared error between predictions and actual values:

$$J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})^2$$

where:
- $h_\theta(x)$ = our prediction = $\theta_0 + \theta_1 x$ (hypothesis)
- $y$ = actual price
- $m$ = number of data points

**Note:** I don't explicitly compute this cost function in the code, but it's the foundation for the gradient formulas that are used.

### 3. **Gradient Descent Algorithm: How It Works**

**Important**: Gradient descent is a **general optimization algorithm** that works with any cost function. It's not unique to linear regression! It's also used in neural networks, logistic regression, and many other models.

The key insight: **Take the partial derivative** (slope) of the cost function with respect to each parameter. This tells us which direction to adjust the parameters.

**How we find the gradients:**

For linear regression with the MSE cost function, we take the partial derivative of $J$ with respect to each parameter.

Taking the partial derivative of $J$ with respect to $\theta_0$:

$$\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)}) = \frac{1}{m} \sum_{i=1}^{m} \text{error}^{(i)}$$

Taking the partial derivative with respect to $\theta_1$:

$$\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)}) \cdot x^{(i)} = \frac{1}{m} \sum_{i=1}^{m} \text{error}^{(i)} \times \text{mileage}^{(i)}$$

These are **exactly** what I compute in the training loop!

**The Algorithm:**

1. Start with initial values (θ₀ = 0, θ₁ = 0)
2. For each epoch:
   - Calculate predictions for all data points
   - Compute errors: `error = prediction - actual`
   - Sum the errors and `error × mileage`
   - Calculate gradient updates:
     - `tmp_θ₀ = learning_rate × (1/m) × Σ(error)`
     - `tmp_θ₁ = learning_rate × (1/m) × Σ(error × mileage)`
   - Update simultaneously:
     - `θ₀ := θ₀ - tmp_θ₀`
     - `θ₁ := θ₁ - tmp_θ₁`
3. Repeat until convergence

**Why subtract the gradient?** If the gradient is positive, predictions are too high → we lower θ. If negative, we raise it.

### 4. **Feature Normalization**
Since mileage values can be large (e.g., 100,000 km), we scale them to the range [0, 1]:

**mileage_scaled = (mileage - min) / (max - min)**

This prevents numerical issues and allows faster convergence.

### 5. **Model Evaluation**
We use **R² (R-squared)** to measure model quality:

**R² = 1 - (SS_res / SS_tot)**

- **SS_res** = Σ(actual - prediction)² (residual sum of squares)
- **SS_tot** = Σ(actual - mean)² (total sum of squares)
- R² ranges from 0 to 1 (higher is better)

## Project Structure

- **train.py**: Trains the model using gradient descent and saves weights to `model_weights.json`
- **predict.py**: Loads trained weights and makes price predictions for new mileage values
- **visualize_results.py**: Plots the data and regression line, calculates and displays R²
- **data_analysis.ipynb**: Jupyter notebook with interactive exploration and visualization
- **data.csv**: Training dataset (mileage and price pairs)
- **model_weights.json**: Saved trained parameters (θ₀, θ₁, min/max values)

## Setup & Usage

### Create a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies:
```bash
pip install pandas matplotlib
```

### Train the model:
```bash
python train.py
```
This will train on `data.csv` and save weights to `model_weights.json`.

### Make predictions:
```bash
python predict.py
# Enter mileage when prompted (e.g., 150000)
```

### Visualize results:
```bash
python visualize_results.py
```
Shows the regression line fit and calculates R² score.
