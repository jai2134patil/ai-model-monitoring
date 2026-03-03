import os
import sys

# Add project root to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from utils.alert import send_alert

import streamlit as st
import pandas as pd
import pickle
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score
import shap
import matplotlib.pyplot as plt


st.set_page_config(page_title="AI Model Monitoring Dashboard", layout="wide")

st.title("📊 AI Model Monitoring & Drift Detection")

# ===============================
# Load Data
# ===============================
train_path = os.path.join(PROJECT_ROOT, "data", "train.csv")
live_path = os.path.join(PROJECT_ROOT, "data", "live_data.csv")

train_df = pd.read_csv(train_path)
live_df = pd.read_csv(live_path)

# ===============================
# Load Model
# ===============================
model_path = os.path.join(PROJECT_ROOT, "models", "model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

# ===============================
# Baseline Accuracy
# ===============================
baseline_accuracy = 0.95
st.metric("Baseline Accuracy", baseline_accuracy)

# ===============================
# Concept Drift Check
# ===============================
live_df["default"] = (
    (live_df["loan_amount"] > 28000) &
    (live_df["credit_score"] < 620)
).astype(int)

X_live = live_df.drop("default", axis=1)
y_live = live_df["default"]

y_pred = model.predict(X_live)
live_accuracy = accuracy_score(y_live, y_pred)

st.metric("Live Accuracy", round(live_accuracy, 4))

if live_accuracy < baseline_accuracy - 0.05:
    st.error("Concept Drift Detected ❌")
    send_alert("Concept Drift Detected: Accuracy dropped significantly.")
else:
    st.success("No Significant Concept Drift ✅")

# ===============================
# Data Drift Check (KS Test)
# ===============================
st.subheader("Data Drift Report")

drift_results = []
train_features = train_df.drop("default", axis=1)

for column in train_features.columns:
    stat, p_value = ks_2samp(train_features[column], live_df[column])
    
    drift_results.append({
        "Feature": column,
        "KS Statistic": round(stat, 4),
        "P-value": round(p_value, 4),
        "Drift": "Yes" if p_value < 0.05 else "No"
    })

drift_df = pd.DataFrame(drift_results)
st.dataframe(drift_df)

if "Yes" in drift_df["Drift"].values:
    st.error("Data Drift Present ❌")
    send_alert("Data Drift Detected: Feature distribution shifted.")
else:
    st.success("No Significant Data Drift ✅")

# ===============================
# SHAP Explainability
# ===============================
st.subheader("Feature Importance (SHAP)")

explainer = shap.Explainer(model, train_features)
shap_values = explainer(X_live)

fig = plt.figure()
shap.summary_plot(shap_values, X_live, show=False)
st.pyplot(fig)
