#this script will be used to predict the price of the car, based on its given mileage

import json
import os

def predict_price(mileage, theta0, theta1, km_min, km_max):
    try:
        mileage_scaled = (mileage - km_min) / (km_max - km_min)
         
        # Apply the hypothesis formula
        # estimatePrice(mileage) = theta0 + (theta1 * mileage)
        estimated_price = theta0 + (theta1 * mileage_scaled)

        # Display the result
        print(f"The estimated price for {mileage} km is: {estimated_price}")
        
    except ValueError:
        print("Error: Please enter a valid numerical value for mileage.")
        
if __name__ == "__main__":
    # Get the mileage from the user
    try:
        user_input = input("Please enter a mileage (km): ")
        mileage = float(user_input)
        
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
    
        predict_price(mileage, theta0, theta1, km_min, km_max)  # You can replace these with actual trained values
        
    except ValueError:
        print("Error: Please enter a valid numerical value for mileage.")