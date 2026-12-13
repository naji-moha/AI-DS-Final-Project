
import joblib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl"))

print("MODEL INFORMATION")
print("=" * 40)

print("\nModel type:")
print(type(model))

print("\nPipeline steps:")
for name, step in model.named_steps.items():
    print(name, ":", type(step).__name__)

print("\nModel parameters:")
print(model.named_steps["regressor"].get_params())

print("\nExpected input features:")
print(model.feature_names_in_)

print("\nModel inspection completed.")
