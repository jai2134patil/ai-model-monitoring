import pandas as pd
import numpy as np

np.random.seed(100)

n = 500

# Introduce drift intentionally
data = {
    "income": np.random.normal(65000, 20000, n),  # income shifted higher
    "age": np.random.randint(25, 70, n),          # age range shifted
    "loan_amount": np.random.normal(30000, 10000, n),  # loan amounts higher
    "credit_score": np.random.normal(600, 90, n),      # credit score lower
}

df = pd.DataFrame(data)

df.to_csv("live_data.csv", index=False)

print("Live production data generated with drift.")
