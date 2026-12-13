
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
active_workers = {1, 2, 3}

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

print("WORKER FAILURE AND RECOVERY EXPERIMENT")
print("=" * 55)

experiment_start = time.perf_counter()
failure_time = None
recovery_time = None

for index, (task_id, task_size, category) in enumerate(tasks):

    # Simulate worker 3 failure before task 5
    if index == 4:
        print("\n*** WORKER 3 FAILURE DETECTED ***")
        active_workers.remove(3)
        failure_time = time.perf_counter()

    # Restore worker 3 before task 9
    if index == 8:
        print("\n*** WORKER 3 RECOVERED ***")
        active_workers.add(3)
        recovery_time = time.perf_counter()

    predictions = {}

    for worker_id in active_workers:
        input_data = pd.DataFrame([{
            "task_size": task_size,
            "worker_speed": worker_configs[worker_id],
            "worker_id": worker_id,
            "task_category": category
        }])

        predicted_time = model.predict(input_data)[0]
        predictions[worker_id] = predicted_time

    selected_worker = min(
        active_workers,
        key=lambda w: worker_loads[w] + predictions[w]
    )

    estimated_finish = (
        worker_loads[selected_worker]
        + predictions[selected_worker]
    )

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
        "predicted_time": predictions[selected_worker],
        "actual_time": actual_time,
        "status": result["status"]
    })

    print(
        f"{task_id} | Worker {selected_worker} | "
        f"Predicted: {predictions[selected_worker]:.6f}s | "
        f"Actual: {actual_time:.6f}s | "
        f"Completed"
    )

if recovery_time is None:
    recovery_time = time.perf_counter()

makespan = time.perf_counter() - experiment_start
completed = sum(r["status"] == "completed" for r in results)

recovery_duration = recovery_time - failure_time

print("\nEXPERIMENT SUMMARY")
print("=" * 55)
print(f"Total tasks: {len(tasks)}")
print(f"Completed tasks: {completed}")
print(f"Failed tasks: {len(tasks) - completed}")
print(f"Completion rate: {completed / len(tasks) * 100:.2f}%")
print(f"Makespan: {makespan:.6f}s")
print(f"Worker failure duration: {recovery_duration:.6f}s")

print("\nTASK DISTRIBUTION")
for worker_id in workers:
    count = sum(
        r["worker_id"] == worker_id for r in results
    )
    print(f"Worker {worker_id}: {count} tasks")

df = pd.DataFrame(results)
results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)
df.to_csv(os.path.join(results_dir, "failure_recovery_results.csv"), index=False)

print("\nResults saved:")
print("results/failure_recovery_results.csv")
