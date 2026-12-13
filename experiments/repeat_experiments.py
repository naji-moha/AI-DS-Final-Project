
import random
import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scheduling_system.compare_schedulers import (
    TASKS,
    round_robin,
    least_loaded,
    ml_scheduler
)

from scheduling_system.run_experiments import ExperimentRunner


TRIALS = 10

strategies = {
    "Round Robin": round_robin,
    "Least-Loaded": least_loaded,
    "ML Scheduler": ml_scheduler
}

raw_results = []

random_generator = random.Random(42)

print("\nREPEATED SCHEDULING EXPERIMENTS")
print("=" * 55)

for trial in range(1, TRIALS + 1):

    strategy_names = list(strategies.keys())

    random_generator.shuffle(strategy_names)

    for strategy_name in strategy_names:

        assignments = strategies[strategy_name]()

        runner = ExperimentRunner()

        results, makespan = runner.run_tasks(assignments)

        average_execution = sum(
            result["execution_time"] for result in results
        ) / len(results)

        average_waiting = sum(
            result["waiting_time"] for result in results
        ) / len(results)

        throughput = len(results) / makespan

        raw_results.append({
            "Trial": trial,
            "Algorithm": strategy_name,
            "Completed Tasks": len(results),
            "Makespan": makespan,
            "Throughput": throughput,
            "Average Execution": average_execution,
            "Average Waiting": average_waiting
        })

        print(
            f"Trial {trial:02d} | {strategy_name:15s} | "
            f"Makespan: {makespan:.6f}s"
        )


df = pd.DataFrame(raw_results)

os.makedirs("results", exist_ok=True)

results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

df.to_csv(
    os.path.join(results_dir, "scheduling_trials.csv"),
    index=False
)

summary = df.groupby("Algorithm").agg(
    {
        "Makespan": ["mean", "std"],
        "Throughput": ["mean", "std"],
        "Average Execution": ["mean", "std"],
        "Average Waiting": ["mean", "std"]
    }
)

summary.columns = [
    "_".join(column).strip()
    for column in summary.columns
]

summary = summary.reset_index()

summary.to_csv(
    os.path.join(results_dir, "scheduling_summary.csv"),
    index=False
)

print("\nFINAL REPEATED EXPERIMENT SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nSaved:")
print("results/scheduling_trials.csv")
print("results/scheduling_summary.csv")
