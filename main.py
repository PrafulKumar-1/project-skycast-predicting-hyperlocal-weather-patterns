import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime, timedelta

# Generate synthetic data for microclimate and weather station readings
def generate_synthetic_data(num_samples=100):
    data = {
        'timestamp': [datetime.now() - timedelta(days=i) for i in range(num_samples)],
        'street_temperature': np.random.uniform(5, 30, num_samples),
        'street_humidity': np.random.uniform(40, 90, num_samples),
        'street_wind_speed': np.random.uniform(0, 15, num_samples),
        'station_temperature': np.random.uniform(3, 28, num_samples),
        'station_humidity': np.random.uniform(35, 95, num_samples),
        'station_wind_speed': np.random.uniform(0, 18, num_samples),
        'precipitation': np.random.choice([0, 1], size=num_samples, p=[0.8, 0.2]) # 0: No rain, 1: Rain
    }
    return pd.DataFrame(data)

# Create the synthetic dataset
df = generate_synthetic_data()

# Feature Engineering (example: combining temperature and humidity)
df['street_feels_like'] = 0.81 * df['street_temperature'] + 0.01 * df['street_humidity'] * (0.99 * df['street_temperature'] - 14.3) + 46.3 * (df['street_humidity'] / 100)
df['station_feels_like'] = 0.81 * df['station_temperature'] + 0.01 * df['station_humidity'] * (0.99 * df['station_temperature'] - 14.3) + 46.3 * (df['station_humidity'] / 100)

# Define features (X) and target (y)
features = ['street_temperature', 'street_humidity', 'street_wind_speed', 'station_temperature', 'station_humidity', 'station_wind_speed', 'street_feels_like', 'station_feels_like']
target = 'precipitation'

X = df[features]
y = df[target]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42) # You can adjust hyperparameters
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Example prediction for a new, unseen data point
new_data = pd.DataFrame({
    'street_temperature': [22],
    'street_humidity': [65],
    'street_wind_speed': [5],
    'station_temperature': [20],
    'station_humidity': [70],
    'station_wind_speed': [7],
    'street_feels_like': [23], #Dummy values, these should be calculated from temp and humidity
    'station_feels_like': [21] #Dummy values, these should be calculated from temp and humidity
})

# Ensure the new data has the same columns as the training data
new_data = new_data[features]

prediction = model.predict(new_data)
print(f"Prediction for new data: {prediction[0]} (0: No rain, 1: Rain)")