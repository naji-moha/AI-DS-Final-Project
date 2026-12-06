
import pandas as pd

file_path = "data/task_execution_dataset.csv"

df = pd.read_csv(file_path)

print("\nDATASET OVERVIEW")
print("-" * 40)

print("\nFirst 10 records:")
print(df.head(10))

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nExecution time statistics:")
print(df.groupby("worker_id")["execution_time"].describe())

print("\nAverage execution time by worker and task size:")
print(
    df.groupby(["worker_id", "task_category"])["execution_time"]
    .mean()
    .round(6)
)
