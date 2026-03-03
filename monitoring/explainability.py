import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

# Load model
with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Load datasets
train_df = pd.read_csv("../data/train.csv")
live_df = pd.read_csv("../data/live_data.csv")

X_train = train_df.drop("default", axis=1)
X_live = live_df.copy()

# Create SHAP explainer
explainer = shap.Explainer(model, X_train)

# Compute SHAP values for live data
shap_values = explainer(X_live)

# Plot summary
shap.summary_plot(shap_values, X_live)
