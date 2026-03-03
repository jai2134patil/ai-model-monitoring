import pandas as pd
import pickle
from sklearn.metrics import accuracy_score

# Load model
with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Load live data
live_df = pd.read_csv("../data/live_data.csv")

# Create synthetic ground truth (simulate real production labels)
live_df["default"] = (
    (live_df["loan_amount"] > 28000) &  # changed threshold
    (live_df["credit_score"] < 620)
).astype(int)

X_live = live_df.drop("default", axis=1)
y_live = live_df["default"]

# Predictions
y_pred = model.predict(X_live)

accuracy = accuracy_score(y_live, y_pred)

print("----- Concept Drift Report -----")
print("Live Accuracy:", round(accuracy, 4))

# Baseline accuracy (from earlier)
baseline_accuracy = 0.95  # Replace if needed

if accuracy < baseline_accuracy - 0.05:
    print("Concept Drift Detected ❌")
else:
    print("No Significant Concept Drift ✅")
