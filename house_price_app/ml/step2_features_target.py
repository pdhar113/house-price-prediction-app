import pandas as pd

# Load training data
train = pd.read_csv("train.csv")

# Separate features and target
X = train[['Area', 'Distance']]
y = train['Price']

print("Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())