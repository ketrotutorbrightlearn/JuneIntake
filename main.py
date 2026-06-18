import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Load the dataset
data = pd.read_csv('pc_data.csv')

# Convert comma-formatted prices (e.g., "20,500") to numeric.
price_columns = ['Cost Price', 'Sale Price', 'PC Market Price']
for col in price_columns:
    data[col] = pd.to_numeric(
        data[col].astype(str).str.replace(',', '', regex=False),
        errors='coerce'
    )

# Remove rows with invalid numeric price values.
data = data.dropna(subset=price_columns)
# Display the first few rows of the dataset
print(data.head())

# --based on the 3 variables (Cost Price	,Sale Price	,PC Market Price)
# f(X)=mx+c
#  y=3x+4   (x=1)=  y=3(1)+4=7       x=2 y=3(2)+4=10   (1,7) (2,10) (3,13) (4,16) (5,19)
X = data[['Cost Price', 'Sale Price']]
y = data['PC Market Price']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42)

# print the shapes of the training and testing sets

print ("print the shapes of the training and testing sets")
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# Train a linear regression model
from sklearn.linear_model import LinearRegression

# Create a linear regression model
model = LinearRegression()

# Train the model on the training data
model.fit(X_train, y_train)

# Make predictions on the testing data
y_pred = model.predict(X_test)

# Print the model coefficients
print("Model coefficients:", model.coef_)
print("Model intercept:", model.intercept_)

