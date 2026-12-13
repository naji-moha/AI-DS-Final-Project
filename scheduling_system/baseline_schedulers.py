
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker


class RoundRobinScheduler:

    def __init__(self):

        self.workers = {
            1: Worker(1, 1.0),
            2: Worker(2, 0.65),
            3: Worker(3, 0.35)
        }

        self.worker_ids = list(self.workers.keys())
        self.current_index = 0

    def assign_task(self, task_id, task_size):

        worker_id = self.worker_ids[self.current_index]

        self.current_index = (
            self.current_index + 1
        ) % len(self.worker_ids)

        return self.workers[worker_id].execute_task(
            task_id,
            task_size
        )


class LeastLoadedScheduler:

    def __init__(self):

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

    def assign_task(self, task_id, task_size):

        worker_id = min(
            self.worker_loads,
            key=self.worker_loads.get
        )

        result = self.workers[worker_id].execute_task(
            task_id,
            task_size
        )

        self.worker_loads[worker_id] += result["execution_time"]

        return result


if __name__ == "__main__":

    tasks = [
        ("TASK-001", 5),
        ("TASK-002", 10),
        ("TASK-003", 20),
        ("TASK-004", 5),
        ("TASK-005", 10),
        ("TASK-006", 20)
    ]

    round_robin = RoundRobinScheduler()
    least_loaded = LeastLoadedScheduler()

    print("\nROUND ROBIN TEST")
    print("-" * 50)

    for task_id, task_size in tasks:

        result = round_robin.assign_task(
            task_id,
            task_size
        )

        print(
            f"{task_id} -> Worker {result['worker_id']} "
            f"| {result['execution_time']:.6f}s"
        )

    print("\nLEAST-LOADED TEST")
    print("-" * 50)

    for task_id, task_size in tasks:

        result = least_loaded.assign_task(
            task_id,
            task_size
        )

        print(
            f"{task_id} -> Worker {result['worker_id']} "
            f"| {result['execution_time']:.6f}s"
        )
