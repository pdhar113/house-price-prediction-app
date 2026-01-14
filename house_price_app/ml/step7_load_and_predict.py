import pandas as pd
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("house_price_model.pkl")

# -----------------------------
# Load test data (for accuracy)
# -----------------------------
test = pd.read_csv("test.csv")
X_test = test[['Area', 'Distance']]
y_test = test['Price']

# -----------------------------
# Calculate model accuracy (R²)
# -----------------------------
accuracy = model.score(X_test, y_test)
accuracy_percent = round(accuracy * 100, 2)

# -----------------------------
# New prediction (user-like input)
# -----------------------------
area = 1500
distance = 5

prediction = model.predict([[area, distance]])

print("Input:")
print("Area:", area)
print("Distance:", distance)

print("\nPredicted Price (INR):", int(prediction[0]))
print("Model Accuracy (R²):", accuracy_percent, "%")