
import csv
import os
import time
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker

workers = [
    Worker(worker_id=1, speed_factor=1.0),
    Worker(worker_id=2, speed_factor=0.65),
    Worker(worker_id=3, speed_factor=0.35)
]

task_sizes = {
    "small": 5,
    "medium": 10,
    "large": 20
}

repetitions = 10

data_dir = os.path.join(PROJECT_ROOT, "data")
os.makedirs(data_dir, exist_ok=True)

dataset = []

print("\nDATASET GENERATION")
print("-" * 40)

for category, task_size in task_sizes.items():

    for run in range(1, repetitions + 1):

        task_id = f"{category.upper()}-{run:02d}"

        for worker in workers:

            result = worker.execute_task(task_id, task_size)

            row = {
                "task_id": task_id,
                "run": run,
                "task_category": category,
                "task_size": task_size,
                "worker_id": worker.worker_id,
                "worker_speed": worker.speed_factor,
                "execution_time": result["execution_time"],
                "status": result["status"]
            }

            dataset.append(row)

            print(
                f"{task_id} | "
                f"Worker {worker.worker_id} | "
                f"{result['execution_time']:.6f} seconds"
            )

output_file = os.path.join(data_dir, "task_execution_dataset.csv")

with open(output_file, "w", newline="") as file:

    fieldnames = [
        "task_id",
        "run",
        "task_category",
        "task_size",
        "worker_id",
        "worker_speed",
        "execution_time",
        "status"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(dataset)

print("\n" + "-" * 40)
print(f"Dataset generated successfully!")
print(f"Total records: {len(dataset)}")
print(f"Saved to: {output_file}")
