
import pandas as pd
import os

results = {
    "Model": [
        "Per-Worker Mean Baseline",
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "MAE": [
        0.016153,
        0.006021,
        0.000963,
        0.000909
    ],
    "RMSE": [
        0.018756,
        0.007387,
        0.001276,
        0.001183
    ],
    "R2": [
        0.242239,
        0.882441,
        0.996490,
        0.996988
    ]
}

df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

df.to_csv("results/model_comparison.csv", index=False)

print("Model comparison saved successfully!")
print(df)
