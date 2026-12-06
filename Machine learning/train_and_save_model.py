
import pandas as pd
import joblib
import os

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

# Load dataset
df = pd.read_csv("data/task_execution_dataset.csv")

# Select features and target
X = df[["task_size", "worker_speed", "worker_id", "task_category"]]
y = df["execution_time"]

# Split dataset
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["task_id"])
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["worker_id", "task_category"]
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            ["task_size", "worker_speed"]
        )
    ]
)

# Gradient Boosting model
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
    )
])

# Train model
model.fit(X_train, y_train)

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/gradient_boosting_model.pkl")

print("Model trained and saved successfully!")
print("Saved to: models/gradient_boosting_model.pkl")
