import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load and preprocess data
df = pd.read_csv('citywiseAQIindex.csv')
df = df.dropna()

# Use minimum 4 pollutants as features for AQI prediction
pollutants = ['PM10', 'NO2', 'CO', 'SO2', 'O3', 'NO', 'NOx', 'NH3', 'Benzene', 'Toluene', 'Xylene']
selected_features = pollutants[:6]  # Choose first 6 for illustration; adjust as needed

X = df[selected_features]
y = df['PM2.5']  # Target variable for prediction (proxy for AQI)

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Model Performance:")
print(f"Features Used: {selected_features}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R^2 Score: {r2:.2f}")

# Example prediction for a sample row
sample = np.array([X_test.iloc[0]])
predicted_aqi = model.predict(sample)
print(f"Predicted AQI (PM2.5) for first test row: {predicted_aqi[0]:.2f}")
