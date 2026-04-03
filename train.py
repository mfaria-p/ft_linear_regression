import pandas as pd
import json

def train_model(data):
    theta0 = 0.0 #need to change these
    theta1 = 0.0
    
    #Normalization (for the gradient descent calculations)
    # Get the min and max of your mileage column
    km_min = data['km'].min()
    km_max = data['km'].max()

    # Create the scaled columns
    data['km_scaled'] = (data['km'] - km_min) / (km_max - km_min)
    
    learning_rate = 0.5 # This is a good starting point IF you normalize
    m = len(data)

    for epoch in range(1000):
        sum0 = 0.0
        sum1 = 0.0
        
        for i in range(m):
            # 1. Get the data point
            mileage = data['km_scaled'][i]
            price = data['price'][i]
            
            # 2. Calculate the error using current thetas
            # estimatePrice(mileage) = theta0 + (theta1 * mileage)
            prediction = theta0 + (theta1 * mileage)
            error = prediction - price
            
            # 3. Add to the sums for the formulas
            # Formula for theta0: error
            sum0 += error
            # Formula for theta1: error * mileage
            sum1 += error * mileage
            
        # 4. Calculate the "tmp" changes
        # tmp = learningRate * (1/m) * sum
        tmp_theta0 = learning_rate * (1/m) * sum0
        tmp_theta1 = learning_rate * (1/m) * sum1
        
        # 5. SIMULTANEOUS UPDATE
        # Subtract the gradients from the current thetas
        #We subtract the temporary values because we want to move downhill toward the minimum error.
        # If the gradient ($tmp\theta$) is positive, it means your prediction is too high; subtracting it lowers the value.
        # If the gradient ($tmp\theta$) is negative, it means your prediction is too low; subtracting a negative number (which adds it) raises the value
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1
        if epoch % 100 == 0: # Print every 100 epochs
            print(f"Epoch {epoch}: theta0: {theta0}, theta1: {theta1}")

    print(f"Training complete! theta0: {theta0}, theta1: {theta1}")


    weights = {
        "theta0": float(theta0),
        "theta1": float(theta1),
        "km_min": float(km_min),
        "km_max": float(km_max)
    }

    with open("model_weights.json", "w") as f:
        json.dump(weights, f)
    
    

if __name__ == "__main__":
    data = pd.read_csv('data.csv')
    train_model(data)
    