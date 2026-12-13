
import pandas as pd
import joblib
import os
import random
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scheduling_system.run_experiments import ExperimentRunner

# Load trained model
model = joblib.load(os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl"))

TASKS = [
    ("TASK-001", 5), ("TASK-002", 10), ("TASK-003", 20),
    ("TASK-004", 5), ("TASK-005", 20), ("TASK-006", 10),
    ("TASK-007", 5), ("TASK-008", 10), ("TASK-009", 20),
    ("TASK-010", 10), ("TASK-011", 5), ("TASK-012", 20)
]

WORKER_SPEEDS = {
    1: 1.0,
    2: 0.65,
    3: 0.35
}

NOISE_LEVELS = [0.0, 0.10, 0.20, 0.40]
TRIALS = 10


def create_ml_assignments(noise_level, seed):
    random.seed(seed)

    worker_loads = {1: 0.0, 2: 0.0, 3: 0.0}
    assignments = []

    for task_id, task_size in TASKS:

        category = (
            "small" if task_size <= 5
            else "medium" if task_size <= 10
            else "large"
        )

        estimated_finish = {}

        for worker_id, speed in WORKER_SPEEDS.items():

            task_data = pd.DataFrame([{
                "task_size": task_size,
                "worker_speed": speed,
                "worker_id": worker_id,
                "task_category": category
            }])

            predicted_time = float(model.predict(task_data)[0])

            # Apply multiplicative prediction noise
            noise = random.uniform(-noise_level, noise_level)
            noisy_prediction = max(
                0.000001,
                predicted_time * (1 + noise)
            )

            estimated_finish[worker_id] = (
                worker_loads[worker_id] + noisy_prediction
            )

        selected_worker = min(
            estimated_finish,
            key=estimated_finish.get
        )

        predicted_task_time = (
            estimated_finish[selected_worker]
            - worker_loads[selected_worker]
        )

        worker_loads[selected_worker] += predicted_task_time

        assignments.append(
            (task_id, task_size, selected_worker)
        )

    return assignments


def run_experiment(noise_level, trial):

    assignments = create_ml_assignments(
        noise_level,
        seed=1000 + trial
    )

    runner = ExperimentRunner()
    results, makespan = runner.run_tasks(assignments)

    average_waiting = sum(
        result["waiting_time"] for result in results
    ) / len(results)

    throughput = len(results) / makespan

    return {
        "noise_level": noise_level,
        "trial": trial,
        "makespan": makespan,
        "throughput": throughput,
        "average_waiting": average_waiting,
        "completed_tasks": len(results)
    }


if __name__ == "__main__":

    all_results = []

    print("\nPREDICTION NOISE EXPERIMENT")
    print("=" * 65)

    for noise_level in NOISE_LEVELS:

        print(f"\nPrediction noise: {noise_level * 100:.0f}%")
        print("-" * 50)

        for trial in range(1, TRIALS + 1):

            result = run_experiment(noise_level, trial)
            all_results.append(result)

            print(
                f"Trial {trial:02d} | "
                f"Makespan: {result['makespan']:.6f}s | "
                f"Throughput: {result['throughput']:.2f}"
            )

    results_df = pd.DataFrame(all_results)

    summary = results_df.groupby("noise_level").agg({
        "makespan": ["mean", "std"],
        "throughput": ["mean", "std"],
        "average_waiting": ["mean", "std"]
    }).reset_index()

    print("\nFINAL PREDICTION NOISE SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))

    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    results_df.to_csv(
        os.path.join(results_dir, "prediction_noise_trials.csv"),
        index=False
    )

    summary.to_csv(
        os.path.join(results_dir, "prediction_noise_summary.csv"),
        index=False
    )

    print("\nResults saved:")
    print("results/prediction_noise_trials.csv")
    print("results/prediction_noise_summary.csv")
