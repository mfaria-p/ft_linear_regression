import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import os


def calculate_r_squared(data, theta0, theta1):
    """Calculate R-squared (coefficient of determination)"""
    # 1. Calculate the average price
    mean_price = data['price'].mean()

    # 2. Get predictions for all mileage points
    # prediction = theta0 + (theta1 * km_scaled) 
    data['prediction'] = theta0 + (theta1 * data['km_scaled'])

    # 3. Calculate Sum of Squares
    ss_res = ((data['price'] - data['prediction'])**2).sum() # Residual Sum of Squares (SS_res)
    ss_tot = ((data['price'] - mean_price)**2).sum() # Total Sum of Squares (SS_tot) - how much the actual prices vary from the mean price

    # 4. Final Score
    r_squared = 1 - (ss_res / ss_tot)
    return r_squared


def visualize_plot(data, theta0, theta1, km_min, km_max):    
    # 1. Plot the raw data points [cite: 94, 205]
    plt.scatter(data['km'], data['price'], color='blue', label='Data Points')

    # 2. Generate the regression line 
    # We take the min and max mileage to draw a straight line
    x_range = np.array([data['km'].min(), data['km'].max()])

    # Normalize these two points so the model can understand them
    x_scaled = (x_range - km_min) / (km_max - km_min)
    y_pred = theta0 + (theta1 * x_scaled)

    plt.plot(x_range, y_pred, color='red', linewidth=3, label='Regression Line')

    plt.xlabel('Mileage (km)')
    plt.ylabel('Price')
    plt.title('Car Price Regression')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    data = pd.read_csv('data.csv')
    
    # Try to load the weights
    if os.path.exists("model_weights.json"):
        with open("model_weights.json", "r") as f:
            weights = json.load(f)
        theta0 = weights["theta0"]
        theta1 = weights["theta1"]
        km_min = weights["km_min"]
        km_max = weights["km_max"]
    else:
        # If no training has happened, set to 0 as per instructions
        theta0 = 0.0
        theta1 = 0.0
        km_min = 0 # These won't be used if thetas are 0
        km_max = 1
    
    # Calculate normalized km for R-squared calculation
    data['km_scaled'] = (data['km'] - km_min) / (km_max - km_min)
    
    # Calculate and display R-squared
    r_squared = calculate_r_squared(data, theta0, theta1)
    print(f"Precision: {r_squared * 100:.2f}%")
            
    visualize_plot(data, theta0, theta1, km_min, km_max)  