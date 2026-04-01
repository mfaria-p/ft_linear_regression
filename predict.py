#this script will be used to predict the price of the car, based on its given mileage

def predict_price(mileage, theta0, theta1):
    try: 
        # Apply the hypothesis formula
        # estimatePrice(mileage) = theta0 + (theta1 * mileage)
        estimated_price = theta0 + (theta1 * mileage)

        # Display the result
        print(f"The estimated price for {mileage} km is: {estimated_price}")
        
    except ValueError:
        print("Error: Please enter a valid numerical value for mileage.")
        
if __name__ == "__main__":
    # Get the mileage from the user
    try:
        user_input = input("Please enter a mileage (km): ")
        mileage = float(user_input)
        predict_price(mileage, theta0=0.0, theta1=0.0)  # You can replace these with actual trained values
        
    except ValueError:
        print("Error: Please enter a valid numerical value for mileage.")