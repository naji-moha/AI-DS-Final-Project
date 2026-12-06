
import time
from dataclasses import dataclass


@dataclass
class Worker:
    worker_id: int
    speed_factor: float

    def execute_task(self, task_id: str, task_size: int):
        if task_size <= 0:
            raise ValueError("Task size must be positive")

        start_time = time.perf_counter()

        iterations = int(
            task_size * 50_000 / self.speed_factor
        )

        result = 0

        for i in range(iterations):
            result = (result * 31 + i) % 1_000_003

        execution_time = time.perf_counter() - start_time

        return {
            "task_id": task_id,
            "worker_id": self.worker_id,
            "task_size": task_size,
            "execution_time": execution_time,
            "result": result,
            "status": "completed"
        }


if __name__ == "__main__":

    workers = [
        Worker(worker_id=1, speed_factor=1.0),
        Worker(worker_id=2, speed_factor=0.65),
        Worker(worker_id=3, speed_factor=0.35)
    ]

    task_size = 10

    print("\nDISTRIBUTED WORKER TEST")
    print("-" * 40)

    for worker in workers:
        result = worker.execute_task("TASK-001", task_size)

        print(f"\nWorker: {result['worker_id']}")
        print(f"Task: {result['task_id']}")
        print(f"Execution time: {result['execution_time']:.6f} seconds")
        print(f"Status: {result['status']}")
