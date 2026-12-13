
import time
import joblib
import pandas as pd
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker

model = joblib.load(os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl"))

TASKS = [
    ("TASK-001", 5, "small"),
    ("TASK-002", 10, "medium"),
    ("TASK-003", 20, "large"),
    ("TASK-004", 5, "small"),
    ("TASK-005", 10, "medium"),
    ("TASK-006", 20, "large"),
    ("TASK-007", 5, "small"),
    ("TASK-008", 10, "medium"),
    ("TASK-009", 20, "large"),
    ("TASK-010", 5, "small"),
    ("TASK-011", 10, "medium"),
    ("TASK-012", 20, "large")
]

TRIALS = 10

all_results = []
trial_makespans = {}

print("REPEATED WORKER PERFORMANCE DRIFT EXPERIMENT")
print("=" * 60)

for trial in range(1, TRIALS + 1):

    worker_configs = {
        1: 1.0,
        2: 0.65,
        3: 0.35
    }

    workers = {
        worker_id: Worker(worker_id, speed)
        for worker_id, speed in worker_configs.items()
    }

    worker_loads = {1: 0.0, 2: 0.0, 3: 0.0}

    trial_results = []

    start_time = time.perf_counter()

    for index, (task_id, task_size, category) in enumerate(TASKS):

        if index == 6:
            worker_configs[1] = 0.5
            workers[1].speed_factor = 0.5

        predictions = {}

        for worker_id in workers:

            input_data = pd.DataFrame([{
                "task_size": task_size,
                "worker_speed": worker_configs[worker_id],
                "worker_id": worker_id,
                "task_category": category
            }])

            predictions[worker_id] = model.predict(input_data)[0]

        selected_worker = min(
            workers,
            key=lambda w: worker_loads[w] + predictions[w]
        )

        predicted_time = predictions[selected_worker]

        execution_start = time.perf_counter()

        result = workers[selected_worker].execute_task(
            task_id,
            task_size
        )

        actual_time = time.perf_counter() - execution_start

        worker_loads[selected_worker] += actual_time

        trial_results.append({
            "trial": trial,
            "task_id": task_id,
            "worker_id": selected_worker,
            "worker_speed": worker_configs[selected_worker],
            "predicted_time": predicted_time,
            "actual_time": actual_time,
            "absolute_error": abs(actual_time - predicted_time),
            "status": result["status"]
        })

    makespan = time.perf_counter() - start_time
    trial_makespans[trial] = makespan

    completed = sum(
        r["status"] == "completed"
        for r in trial_results
    )

    average_error = sum(
        r["absolute_error"]
        for r in trial_results
    ) / len(trial_results)

    all_results.extend(trial_results)

    print(
        f"Trial {trial:02d} | "
        f"Makespan: {makespan:.6f}s | "
        f"MAE: {average_error:.6f}s | "
        f"Completed: {completed}/12"
    )

df = pd.DataFrame(all_results)

summary = df.groupby("trial").agg(
    prediction_mae=("absolute_error", "mean"),
    completed_tasks=("status", lambda x: (x == "completed").sum())
).reset_index()
summary["total_execution_time"] = summary["trial"].map(trial_makespans)

print("\nREPEATED EXPERIMENT SUMMARY")
print("=" * 60)

print(
    f"Mean total execution time: "
    f"{summary['total_execution_time'].mean():.6f}s"
)

print(
    f"Std total execution time: "
    f"{summary['total_execution_time'].std():.6f}s"
)

print(
    f"Mean prediction MAE: "
    f"{summary['prediction_mae'].mean():.6f}s"
)

print(
    f"Std prediction MAE: "
    f"{summary['prediction_mae'].std():.6f}s"
)

print(
    f"Average completed tasks: "
    f"{summary['completed_tasks'].mean():.2f}/12"
)

results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

df.to_csv(
    os.path.join(results_dir, "performance_drift_trials.csv"),
    index=False
)

summary.to_csv(
    os.path.join(results_dir, "performance_drift_summary.csv"),
    index=False
)

print("\nResults saved:")
print("results/performance_drift_trials.csv")
print("results/performance_drift_summary.csv")
