import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# -----------------------------
# Load training data
# -----------------------------
train = pd.read_csv("train.csv")
X_train = train[['Area', 'Distance']]
y_train = train['Price']

# -----------------------------
# Train model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Save trained model
# -----------------------------
joblib.dump(model, "house_price_model.pkl")

print("Model saved as house_price_model.pkl")