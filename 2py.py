# Linear Regression with California Housing Dataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Load dataset
data = fetch_california_housing()
# Features and target
X = data.data
y = data.target
# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Create Linear Regression model
model = LinearRegression()
# Train model
model.fit(X_train, y_train)
# Prediction
y_pred = model.predict(X_test)
# Model evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
# Compare actual vs predicted values
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("California Housing: Actual vs Predicted")
plt.show()
# Display coefficients
print("\nModel Coefficients:")
print(model.coef_)
print("\nIntercept:")
print(model.intercept_)