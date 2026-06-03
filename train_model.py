import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# load dataset
data = pd.read_csv("synthetic_data.csv")

# encode labels
data["stress"] = data["stress"].map({
    "CALM": 0,
    "MODERATE": 1,
    "HIGH": 2
})

# features & labels
X = data[["bpm", "hrv"]]
y = data["stress"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# prediction
y_pred = model.predict(X_test)

# accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# save model
joblib.dump(model, "stress_model.pkl")

print("Model saved!")