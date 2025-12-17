import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# import numpy as np
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('Ass1_dataset.csv')

# Features and target
X = data[['Attendance_Hours']]
y = data['Final_Marks']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
#r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
#print(f"R^2 Score: {r2:.2f}")

# Get model coefficients
print("Coefficients:")
print(f"  Attendance_Hours: {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# Plot predicted vs actual
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Final Marks")
plt.ylabel("Predicted Final Marks")
plt.title("Actual vs Predicted Final Marks")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.show()
