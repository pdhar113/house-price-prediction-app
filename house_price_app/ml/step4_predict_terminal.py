import pandas as pd
from sklearn.linear_model import LinearRegression

# Load training data
train = pd.read_csv("train.csv")

# Separate features and target
X = train[['Area', 'Distance']]
y = train['Price']

# Train the model
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Prediction
# -----------------------------
area = 1200        # sq ft
distance = 8       # km

prediction = model.predict([[area, distance]])

# -----------------------------
# Confidence (R² score)
# -----------------------------
confidence = model.score(X, y)   # on training data
confidence_percent = round(confidence * 100, 2)

print("Input:")
print("Area:", area, "sq ft")
print("Distance:", distance, "km")

print("\nPredicted Price (INR):", int(prediction[0]))
print("Model Confidence Level:", confidence_percent, "%")
