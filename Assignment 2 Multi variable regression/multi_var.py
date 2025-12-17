import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Load Housing Dataset from CSV
# Read the housing dataset CSV file
housing_data = pd.read_csv('housing_dataset.csv')

# Extract features (first 5 columns) and target (price column)
X = housing_data.iloc[:, :-1].values  # All columns except the last one
y = housing_data['price'].values      # Last column (price)

print(f"Dataset loaded: {X.shape[0]} samples with {X.shape[1]} features")
print("Features: area_sqft, bedrooms, bathrooms, age_years, location_score")
print("Target: price")
print("----------------------------------------")

# 2. Split Data into Training and Testing Sets
# This helps evaluate the model's performance on unseen data.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create and Train the Model
# Initialize the Linear Regression model
model = LinearRegression()

# Train the model using the training data
model.fit(X_train, y_train)

# 4. Analyze the Results
# Get the model's learned parameters
intercept = model.intercept_
coefficients = model.coef_

print(f"## Model Analysis ##")
print(f"Intercept (β₀): {intercept:.4f}")
print("Coefficients:")
feature_names = ['area_sqft', 'bedrooms', 'bathrooms', 'age_years', 'location_score']
for i, (name, coef) in enumerate(zip(feature_names, coefficients), 1):
    print(f"  β{i} ({name}): {coef:.4f}")
print("----------------------------------------")

# 5. Make Predictions
# Use the trained model to make predictions on the test set
y_pred = model.predict(X_test)

# 6. Evaluate the Model
# Compare the model's predictions with the actual values
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

print(f"## Model Performance ##")
print(f"R-squared (R²): {r2:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print("----------------------------------------")

# 7. Display Model Accuracy Summary
print(f"## Model Accuracy Summary ##")
print(f"R² Score: {r2:.4f} (Higher is better, 1.0 is perfect)")
print(f"  - {r2*100:.2f}% of variance in prices is explained by the model")
print(f"RMSE: {rmse:.2f} (Lower is better)")
print(f"  - Average prediction error: Rs. {rmse:.2f}")
print(f"MAE: {mae:.2f} (Lower is better)")
print(f"  - Average absolute error: Rs. {mae:.2f}")
print("----------------------------------------")

# Example of predicting a new data point
new_data_point = np.array([[1500, 3, 2, 5, 80]])  # A new house sample
prediction = model.predict(new_data_point)
print(f"Prediction for new house {new_data_point[0]}: Rs. {prediction[0]:.2f}")
