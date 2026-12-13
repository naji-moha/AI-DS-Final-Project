
import time
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from workers.worker import Worker


class ExperimentRunner:

    def __init__(self):

        self.worker_configs = {
            1: 1.0,
            2: 0.65,
            3: 0.35
        }

        self.workers = {
            worker_id: Worker(worker_id, speed)
            for worker_id, speed in self.worker_configs.items()
        }

    def execute_task(self, task_id, task_size, worker_id, arrival_time):

        worker = self.workers[worker_id]

        start_time = time.perf_counter()

        result = worker.execute_task(task_id, task_size)

        finish_time = time.perf_counter()

        result["arrival_time"] = arrival_time
        result["start_time"] = start_time
        result["finish_time"] = finish_time

        result["waiting_time"] = start_time - arrival_time

        return result

    def run_tasks(self, assignments):

        results = []

        start_time = time.perf_counter()

        with ThreadPoolExecutor(max_workers=1) as executor_1, \
             ThreadPoolExecutor(max_workers=1) as executor_2, \
             ThreadPoolExecutor(max_workers=1) as executor_3:

            executors = {
                1: executor_1,
                2: executor_2,
                3: executor_3
            }

            futures = []

            for task_id, task_size, worker_id in assignments:

                arrival_time = time.perf_counter()

                future = executors[worker_id].submit(
                    self.execute_task,
                    task_id,
                    task_size,
                    worker_id,
                    arrival_time
                )

                futures.append(future)

            for future in as_completed(futures):
                results.append(future.result())

        makespan = time.perf_counter() - start_time

        return results, makespan


if __name__ == "__main__":

    tasks = [
        ("TASK-001", 5, 1),
        ("TASK-002", 10, 2),
        ("TASK-003", 20, 3),
        ("TASK-004", 5, 1),
        ("TASK-005", 10, 2),
        ("TASK-006", 20, 3)
    ]

    runner = ExperimentRunner()

    results, makespan = runner.run_tasks(tasks)

    print("\nWORKER QUEUE TEST")
    print("-" * 55)

    for result in sorted(results, key=lambda x: x["task_id"]):

        print(f"\nTask: {result['task_id']}")
        print(f"Worker: {result['worker_id']}")
        print(f"Execution time: {result['execution_time']:.6f}s")
        print(f"Waiting time: {result['waiting_time']:.6f}s")

    print("\nEXPERIMENT SUMMARY")
    print("-" * 55)

    print(f"Completed tasks: {len(results)}")
    print(f"Makespan: {makespan:.6f}s")
