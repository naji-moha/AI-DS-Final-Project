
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

worker_configs = {
    1: 1.0,
    2: 0.65,
    3: 0.35
}

workers = {
    worker_id: Worker(worker_id, speed)
    for worker_id, speed in worker_configs.items()
}

worker_loads = {worker_id: 0.0 for worker_id in workers}

tasks = [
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

results = []

print("WORKER PERFORMANCE DRIFT EXPERIMENT")
print("=" * 55)

experiment_start = time.perf_counter()

for index, (task_id, task_size, category) in enumerate(tasks):

    # Simulate Worker 1 becoming slower halfway through
    if index == 6:
        print("\n*** WORKER 1 PERFORMANCE DEGRADATION ***")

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

    start = time.perf_counter()

    result = workers[selected_worker].execute_task(
        task_id,
        task_size
    )

    actual_time = time.perf_counter() - start

    worker_loads[selected_worker] += actual_time

    results.append({
        "task_id": task_id,
        "task_size": task_size,
        "worker_id": selected_worker,
        "worker_speed": worker_configs[selected_worker],
        "predicted_time": predicted_time,
        "actual_time": actual_time,
        "status": result["status"]
    })

    print(
        f"{task_id} | Worker {selected_worker} | "
        f"Speed: {worker_configs[selected_worker]} | "
        f"Predicted: {predicted_time:.6f}s | "
        f"Actual: {actual_time:.6f}s"
    )

makespan = time.perf_counter() - experiment_start

completed = sum(
    result["status"] == "completed"
    for result in results
)

print("\nEXPERIMENT SUMMARY")
print("=" * 55)
print(f"Total tasks: {len(tasks)}")
print(f"Completed tasks: {completed}")
print(f"Failed tasks: {len(tasks) - completed}")
print(f"Completion rate: {completed / len(tasks) * 100:.2f}%")
print(f"Makespan: {makespan:.6f}s")

print("\nTASK DISTRIBUTION")
for worker_id in workers:
    count = sum(
        result["worker_id"] == worker_id
        for result in results
    )
    print(f"Worker {worker_id}: {count} tasks")

df = pd.DataFrame(results)

results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

df.to_csv(
    os.path.join(results_dir, "performance_drift_results.csv"),
    index=False
)

print("\nResults saved:")
print("results/performance_drift_results.csv")
