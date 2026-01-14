import pandas as pd
from sklearn.linear_model import LinearRegression

# -----------------------------
# Load training data
# -----------------------------
train = pd.read_csv("train.csv")
X_train = train[['Area', 'Distance']]
y_train = train['Price']

# -----------------------------
# Train the model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Load test data
# -----------------------------
test = pd.read_csv("test.csv")
X_test = test[['Area', 'Distance']]
y_test = test['Price']

# -----------------------------
# Evaluate confidence on test data
# -----------------------------
confidence = model.score(X_test, y_test)
confidence_percent = round(confidence * 100, 2)

print("Model Confidence on UNSEEN Test Data:", confidence_percent, "%")