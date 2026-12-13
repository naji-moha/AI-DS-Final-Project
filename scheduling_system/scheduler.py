
import pandas as pd
import joblib
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker


class MLScheduler:

    def __init__(self):

        self.model = joblib.load(
            os.path.join(PROJECT_ROOT, "models", "gradient_boosting_model.pkl")
        )

        self.workers = {
            1: Worker(1, 1.0),
            2: Worker(2, 0.65),
            3: Worker(3, 0.35)
        }

        self.worker_loads = {
            1: 0.0,
            2: 0.0,
            3: 0.0
        }

    def predict_execution_time(self, task_size, worker_id):

        worker = self.workers[worker_id]

        task_category = (
            "small" if task_size <= 5
            else "medium" if task_size <= 10
            else "large"
        )

        task_data = pd.DataFrame([{
            "task_size": task_size,
            "worker_speed": worker.speed_factor,
            "worker_id": worker_id,
            "task_category": task_category
        }])

        prediction = self.model.predict(task_data)[0]

        return max(float(prediction), 0.0)

    def assign_task(self, task_id, task_size):

        predictions = {}

        for worker_id in self.workers:

            predicted_time = self.predict_execution_time(
                task_size,
                worker_id
            )

            estimated_finish = (
                self.worker_loads[worker_id] + predicted_time
            )

            predictions[worker_id] = {
                "predicted_time": predicted_time,
                "estimated_finish": estimated_finish
            }

        selected_worker = min(
            predictions,
            key=lambda worker_id:
                predictions[worker_id]["estimated_finish"]
        )

        self.worker_loads[selected_worker] += (
            predictions[selected_worker]["predicted_time"]
        )

        return {
            "task_id": task_id,
            "task_size": task_size,
            "selected_worker": selected_worker,
            "predictions": predictions
        }


if __name__ == "__main__":

    scheduler = MLScheduler()

    tasks = [
        ("TASK-001", 5),
        ("TASK-002", 10),
        ("TASK-003", 20),
        ("TASK-004", 5),
        ("TASK-005", 10),
        ("TASK-006", 20)
    ]

    print("\nML SCHEDULER TEST")
    print("-" * 50)

    for task_id, task_size in tasks:

        result = scheduler.assign_task(
            task_id,
            task_size
        )

        print(f"\nTask: {result['task_id']}")
        print(f"Task size: {result['task_size']}")

        for worker_id, details in result["predictions"].items():

            print(
                f"Worker {worker_id}: "
                f"Predicted time = "
                f"{details['predicted_time']:.6f}s, "
                f"Estimated finish = "
                f"{details['estimated_finish']:.6f}s"
            )

        print(
            f"Selected worker: "
            f"{result['selected_worker']}"
        )
