
import pandas as pd
import joblib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scheduling_system.run_experiments import ExperimentRunner


TASKS = [
    ("TASK-001", 5),
    ("TASK-002", 10),
    ("TASK-003", 20),
    ("TASK-004", 5),
    ("TASK-005", 10),
    ("TASK-006", 20),
    ("TASK-007", 5),
    ("TASK-008", 20),
    ("TASK-009", 10),
    ("TASK-010", 5),
    ("TASK-011", 20),
    ("TASK-012", 10)
]

WORKER_SPEEDS = {
    1: 1.0,
    2: 0.65,
    3: 0.35
}


def round_robin():

    assignments = []

    worker_ids = [1, 2, 3]

    for index, (task_id, task_size) in enumerate(TASKS):

        worker_id = worker_ids[index % len(worker_ids)]

        assignments.append(
            (task_id, task_size, worker_id)
        )

    return assignments


def least_loaded():

    assignments = []

    worker_loads = {
        1: 0.0,
        2: 0.0,
        3: 0.0
    }

    for task_id, task_size in TASKS:

        worker_id = min(
            worker_loads,
            key=worker_loads.get
        )

        assignments.append(
            (task_id, task_size, worker_id)
        )

        estimated_time = (
            task_size / WORKER_SPEEDS[worker_id]
        )

        worker_loads[worker_id] += estimated_time

    return assignments


def ml_scheduler():

    model = joblib.load(
        os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl")
    )

    assignments = []

    worker_loads = {
        1: 0.0,
        2: 0.0,
        3: 0.0
    }

    for task_id, task_size in TASKS:

        predictions = {}

        for worker_id, speed in WORKER_SPEEDS.items():

            category = (
                "small" if task_size <= 5
                else "medium" if task_size <= 10
                else "large"
            )

            task_data = pd.DataFrame([{
                "task_size": task_size,
                "worker_speed": speed,
                "worker_id": worker_id,
                "task_category": category
            }])

            predicted_time = float(
                model.predict(task_data)[0]
            )

            predictions[worker_id] = (
                worker_loads[worker_id] + predicted_time
            )

        selected_worker = min(
            predictions,
            key=predictions.get
        )

        assignments.append(
            (task_id, task_size, selected_worker)
        )

        worker_loads[selected_worker] += (
            predictions[selected_worker]
            - worker_loads[selected_worker]
        )

    return assignments


def run_experiment(name, assignments):

    runner = ExperimentRunner()

    results, makespan = runner.run_tasks(assignments)

    average_execution = sum(
        result["execution_time"] for result in results
    ) / len(results)

    average_waiting = sum(
        result["waiting_time"] for result in results
    ) / len(results)

    throughput = len(results) / makespan

    distribution = {
        worker_id: sum(
            1 for result in results
            if result["worker_id"] == worker_id
        )
        for worker_id in WORKER_SPEEDS
    }

    print(f"\n{name}")
    print("-" * 50)

    print(f"Completed tasks: {len(results)}")
    print(f"Makespan: {makespan:.6f}s")
    print(f"Throughput: {throughput:.2f} tasks/second")
    print(f"Average execution: {average_execution:.6f}s")
    print(f"Average waiting: {average_waiting:.6f}s")
    print(f"Worker distribution: {distribution}")

    return {
        "Algorithm": name,
        "Completed Tasks": len(results),
        "Makespan": makespan,
        "Throughput": throughput,
        "Average Execution": average_execution,
        "Average Waiting": average_waiting
    }


if __name__ == "__main__":

    print("\nSCHEDULING ALGORITHM COMPARISON")
    print("=" * 55)

    results = []

    results.append(
        run_experiment("Round Robin", round_robin())
    )

    results.append(
        run_experiment("Least-Loaded", least_loaded())
    )

    results.append(
        run_experiment("ML Scheduler", ml_scheduler())
    )

    results_df = pd.DataFrame(results)

    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)

    results_df.to_csv(
        os.path.join(PROJECT_ROOT, "results", "scheduling_comparison.csv"),
        index=False
    )

    print("\nFINAL COMPARISON")
    print("=" * 55)

    print(
        results_df.sort_values("Makespan").to_string(
            index=False
        )
    )

    print("\nResults saved to results/scheduling_comparison.csv")
