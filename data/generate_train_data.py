import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

data = {
    "income": np.random.normal(50000, 15000, n),
    "age": np.random.randint(21, 65, n),
    "loan_amount": np.random.normal(20000, 8000, n),
    "credit_score": np.random.normal(650, 70, n),
}

df = pd.DataFrame(data)

# Target variable
df["default"] = (
    (df["loan_amount"] > 25000) &
    (df["credit_score"] < 600)
).astype(int)

df.to_csv("train.csv", index=False)

print("Training data generated successfully.")
