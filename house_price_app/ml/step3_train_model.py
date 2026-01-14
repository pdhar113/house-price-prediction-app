import pandas as pd
from sklearn.linear_model import LinearRegression

# Load training data
train = pd.read_csv("train.csv")

# Separate features and target
X = train[['Area', 'Distance']]
y = train['Price']

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Display learned parameters
print("Intercept (Base Price):", int(model.intercept_))
print("Coefficient for Area:", int(model.coef_[0]))
print("Coefficient for Distance:", int(model.coef_[1]))