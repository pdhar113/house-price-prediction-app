from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# -----------------------------
# Load trained model ONCE
# -----------------------------
model = joblib.load("house_price_model.pkl")

# -----------------------------
# Load test data for confidence
# -----------------------------
test = pd.read_csv("test.csv")
X_test = test[['Area', 'Distance']]
y_test = test['Price']

model_confidence = round(model.score(X_test, y_test) * 100, 2)

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    area = int(request.form['area'])
    distance = int(request.form['distance'])

    predicted_price = model.predict([[area, distance]])[0]

    return render_template(
        "result.html",
        price=int(predicted_price),
        confidence=model_confidence
    )

if __name__ == "__main__":
    app.run(debug=True)