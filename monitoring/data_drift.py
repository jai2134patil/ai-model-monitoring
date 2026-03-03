import pandas as pd
from scipy.stats import ks_2samp

# Load datasets
train_df = pd.read_csv("../data/train.csv")
live_df = pd.read_csv("../data/live_data.csv")

# Remove target if present
if "default" in train_df.columns:
    train_df = train_df.drop("default", axis=1)

print("----- Data Drift Report -----")

drift_detected = False

for column in train_df.columns:
    stat, p_value = ks_2samp(train_df[column], live_df[column])
    
    print(f"\nFeature: {column}")
    print(f"KS Statistic: {stat:.4f}")
    print(f"P-value: {p_value:.4f}")

    if p_value < 0.05:
        print("Drift Detected ❌")
        drift_detected = True
    else:
        print("No Drift ✅")

if drift_detected:
    print("\nOverall Status: DATA DRIFT PRESENT")
else:
    print("\nOverall Status: NO SIGNIFICANT DRIFT")
