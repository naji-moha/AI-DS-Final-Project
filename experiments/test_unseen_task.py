
import pandas as pd
import joblib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker

# Load the trained model
model = joblib.load(os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl"))

# Worker configurations
workers = {
    1: Worker(1, 1.0),
    2: Worker(2, 0.65),
    3: Worker(3, 0.35)
}

# Unseen task size
task_size = 30
task_category = "large"

results = []

print("\nUNSEEN TASK SIZE EXPERIMENT")
print("=" * 55)
print(f"Task size: {task_size}")
print("Training task sizes: 5, 10, 20")
print("Testing task size: 30")
print("=" * 55)

for worker_id, worker in workers.items():

    task_data = pd.DataFrame([{
        "task_size": task_size,
        "worker_speed": worker.speed_factor,
        "worker_id": worker_id,
        "task_category": task_category
    }])

    predicted_time = float(model.predict(task_data)[0])

    actual_result = worker.execute_task(
        f"UNSEEN-{worker_id}",
        task_size
    )

    actual_time = actual_result["execution_time"]

    absolute_error = abs(predicted_time - actual_time)

    results.append({
        "worker_id": worker_id,
        "predicted_time": predicted_time,
        "actual_time": actual_time,
        "absolute_error": absolute_error
    })

    print(f"\nWorker: {worker_id}")
    print(f"Predicted time: {predicted_time:.6f}s")
    print(f"Actual time:    {actual_time:.6f}s")
    print(f"Absolute error: {absolute_error:.6f}s")

# Calculate evaluation metrics
results_df = pd.DataFrame(results)

mae = results_df["absolute_error"].mean()

print("\nEXPERIMENT SUMMARY")
print("=" * 55)
print(f"Mean Absolute Error: {mae:.6f}s")

results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

results_df.to_csv(
    os.path.join(results_dir, "unseen_task_results.csv"),
    index=False
)

print("\nResults saved to results/unseen_task_results.csv")
