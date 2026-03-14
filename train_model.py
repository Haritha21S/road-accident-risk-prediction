import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# create models folder if missing
os.makedirs("models", exist_ok=True)

data = pd.read_csv("data/data.csv")

X = data[['weather','road','traffic','speed']]
y = data['accident']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()

model.fit(X_train, y_train)

pickle.dump(model, open("models/model.pkl", "wb"))

print("Model trained and saved successfully!")