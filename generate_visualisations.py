
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != PROJECT_ROOT:
    os.chdir(PROJECT_ROOT)

RESULTS = "results"
FIGURES = "figures"

os.makedirs(FIGURES, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (9, 5.5),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.autolayout": True
})


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def find_csv(filename):
    path = os.path.join(RESULTS, filename)

    if not os.path.exists(path):
        print(f"MISSING: {path}")
        return None

    return pd.read_csv(path)


def save_plot(filename):
    path = os.path.join(FIGURES, filename)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def find_column(df, candidates):
    lookup = {
        str(column).lower().replace(" ", "_"): column
        for column in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]

    return None


def print_columns(df, filename):
    print(f"\n{filename} columns:")
    print(list(df.columns))


def add_bar_labels(ax, fmt="%.4f"):
    for container in ax.containers:
        if hasattr(container, "patches"):
            ax.bar_label(
                container,
                fmt=fmt,
                padding=3,
                fontsize=8
            )


# --------------------------------------------------
# 1. MODEL COMPARISON: MAE, RMSE AND R2
# --------------------------------------------------

df = find_csv("model_comparison.csv")

if df is not None:
    print_columns(df, "model_comparison.csv")

    model_col = find_column(
        df,
        ["model", "model_name", "algorithm"]
    )

    metrics = [
        ("MAE", ["mae"], "Mean Absolute Error",
         "01_model_mae.png"),
        ("RMSE", ["rmse"], "Root Mean Squared Error",
         "02_model_rmse.png"),
        ("R2", ["r2", "r_squared", "r2_score"],
         "R-squared", "03_model_r2.png")
    ]

    if model_col:
        for metric, candidates, title, filename in metrics:
            col = find_column(df, candidates)

            if col:
                values = pd.to_numeric(
                    df[col], errors="coerce"
                )

                fig, ax = plt.subplots()

                bars = ax.bar(
                    df[model_col].astype(str),
                    values
                )

                ax.set_title(title + " - Model Comparison")
                ax.set_ylabel(metric)
                ax.set_xlabel("Model")
                ax.tick_params(axis="x", rotation=15)

                ax.bar_label(
                    bars,
                    fmt="%.4f",
                    padding=3,
                    fontsize=8
                )

                save_plot(filename)

            else:
                print(f"Could not identify {metric} column.")

    else:
        print("Could not identify model-name column.")


# --------------------------------------------------
# 2. SCHEDULING COMPARISON
# --------------------------------------------------

df = find_csv("scheduling_summary.csv")

if df is not None:
    print_columns(df, "scheduling_summary.csv")

    algorithm_col = find_column(
        df,
        ["algorithm", "scheduler", "scheduling_algorithm"]
    )

    scheduling_metrics = [
        (
            "makespan",
            ["mean_makespan", "makespan_mean", "makespan"],
            "Mean Makespan Comparison",
            "Mean Makespan (seconds)",
            "04_scheduling_makespan.png"
        ),
        (
            "throughput",
            ["mean_throughput", "throughput_mean", "throughput"],
            "Mean Throughput Comparison",
            "Throughput (tasks/second)",
            "05_scheduling_throughput.png"
        ),
        (
            "waiting",
            [
                "average_waiting_mean",
                "mean_avg_waiting_time",
                "mean_waiting_time",
                "avg_waiting_time",
                "mean_avg_wait",
                "avg_waiting",
                "mean_waiting"
            ],
            "Average Waiting Time Comparison",
            "Average Waiting Time (seconds)",
            "06_scheduling_waiting.png"
        )
    ]

    if algorithm_col:
        for key, candidates, title, ylabel, filename in scheduling_metrics:
            metric_col = find_column(df, candidates)

            if metric_col:
                values = pd.to_numeric(
                    df[metric_col], errors="coerce"
                )

                fig, ax = plt.subplots()

                bars = ax.bar(
                    df[algorithm_col].astype(str),
                    values
                )

                ax.set_title(title)
                ax.set_ylabel(ylabel)
                ax.set_xlabel("Scheduling Algorithm")
                ax.tick_params(axis="x", rotation=12)

                ax.bar_label(
                    bars,
                    fmt="%.4f",
                    padding=3,
                    fontsize=8
                )

                save_plot(filename)

            else:
                print(f"Could not identify {key} column.")

    else:
        print("Could not identify algorithm column.")


# --------------------------------------------------
# 3. SCHEDULING TRIALS: MAKESPAN WITH ERROR BARS
# --------------------------------------------------

df = find_csv("scheduling_trials.csv")

if df is not None:
    print_columns(df, "scheduling_trials.csv")

    algorithm_col = find_column(
        df,
        ["algorithm", "scheduler", "scheduling_algorithm"]
    )

    makespan_col = find_column(df, ["makespan"])

    if algorithm_col and makespan_col:
        df[makespan_col] = pd.to_numeric(
            df[makespan_col], errors="coerce"
        )

        grouped = df.groupby(algorithm_col)[makespan_col].agg(
            ["mean", "std"]
        ).reset_index()

        fig, ax = plt.subplots()

        bars = ax.bar(
            grouped[algorithm_col].astype(str),
            grouped["mean"],
            yerr=grouped["std"].fillna(0),
            capsize=5
        )

        ax.set_title("Makespan Across Ten Experimental Trials")
        ax.set_xlabel("Scheduling Algorithm")
        ax.set_ylabel("Makespan (seconds)")
        ax.tick_params(axis="x", rotation=12)

        add_bar_labels(ax, "%.4f")

        save_plot("07_makespan_with_error_bars.png")

    else:
        print("Required columns not identified for trial graph.")


# --------------------------------------------------
# 4. PREDICTION NOISE WITH STANDARD DEVIATION
# --------------------------------------------------

noise_path = os.path.join(
    RESULTS, "prediction_noise_trials.csv"
)

if os.path.exists(noise_path):
    noise = pd.read_csv(noise_path)

    print_columns(noise, "prediction_noise_trials.csv")

    required = [
        "noise_level",
        "trial",
        "makespan",
        "throughput",
        "average_waiting"
    ]

    if all(col in noise.columns for col in required):

        noise_summary = noise.groupby("noise_level").agg(
            makespan_mean=("makespan", "mean"),
            makespan_std=("makespan", "std"),
            throughput_mean=("throughput", "mean"),
            throughput_std=("throughput", "std"),
            waiting_mean=("average_waiting", "mean"),
            waiting_std=("average_waiting", "std")
        ).reset_index()

        noise_summary = noise_summary.sort_values("noise_level")

        print("\nPrediction noise summary:")
        print(noise_summary.to_string(index=False))

        labels = [
            f"{value:.0%}"
            for value in noise_summary["noise_level"]
        ]

        x = np.arange(len(labels))

        fig, ax = plt.subplots()

        bars = ax.bar(
            x,
            noise_summary["makespan_mean"],
            yerr=noise_summary["makespan_std"],
            capsize=6
        )

        ax.set_title(
            "Effect of Prediction Noise on Scheduling Makespan"
        )

        ax.set_xlabel("Prediction Noise Level")
        ax.set_ylabel("Mean Makespan (seconds)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        ax.bar_label(
            bars,
            labels=[
                f"{value:.4f}"
                for value in noise_summary["makespan_mean"]
            ],
            padding=4,
            fontsize=8
        )

        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

        save_plot("08_prediction_noise.png")

    else:
        print("Prediction noise trial columns are incomplete.")

else:
    print("Prediction noise trials file not found.")


# --------------------------------------------------
# 5. PERFORMANCE DRIFT
# --------------------------------------------------

df = find_csv("performance_drift_summary.csv")

if df is not None:
    print_columns(df, "performance_drift_summary.csv")

    trial_col = find_column(df, ["trial", "trial_number"])
    execution_col = find_column(df, ["total_execution_time"])
    mae_col = find_column(df, ["prediction_mae"])

    if trial_col and execution_col:
        df[execution_col] = pd.to_numeric(
            df[execution_col], errors="coerce"
        )

        fig, ax = plt.subplots()

        ax.plot(
            df[trial_col],
            df[execution_col],
            marker="o"
        )

        ax.set_title("Total Execution Time During Performance Drift")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Total Execution Time (seconds)")
        ax.grid(alpha=0.3)

        save_plot("09_performance_drift_execution.png")

    else:
        print("Could not identify drift execution columns.")

    if trial_col and mae_col:
        df[mae_col] = pd.to_numeric(
            df[mae_col], errors="coerce"
        )

        fig, ax = plt.subplots()

        ax.plot(
            df[trial_col],
            df[mae_col],
            marker="o"
        )

        ax.set_title("Prediction Error During Performance Drift")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Prediction MAE (seconds)")
        ax.grid(alpha=0.3)

        save_plot("10_performance_drift_mae.png")

    else:
        print("Could not identify drift MAE columns.")

else:
    print("Performance drift summary file not found.")


# --------------------------------------------------
# 6. UNSEEN TASK SIZE
# --------------------------------------------------

unseen_files = (
    glob.glob(os.path.join(RESULTS, "*unseen*.csv"))
    +
    glob.glob(os.path.join(RESULTS, "*generalization*.csv"))
)

if unseen_files:
    df = pd.read_csv(unseen_files[0])

    print_columns(
        df,
        os.path.basename(unseen_files[0])
    )

    worker_col = find_column(df, ["worker", "worker_id"])

    predicted_col = find_column(
        df,
        ["predicted", "predicted_time", "predicted_execution_time"]
    )

    actual_col = find_column(
        df,
        ["actual", "actual_time", "actual_execution_time"]
    )

    if worker_col and predicted_col and actual_col:
        x = np.arange(len(df))
        width = 0.35

        predicted_values = pd.to_numeric(
            df[predicted_col], errors="coerce"
        )

        actual_values = pd.to_numeric(
            df[actual_col], errors="coerce"
        )

        fig, ax = plt.subplots()

        predicted_bars = ax.bar(
            x - width / 2,
            predicted_values,
            width,
            label="Predicted"
        )

        actual_bars = ax.bar(
            x + width / 2,
            actual_values,
            width,
            label="Actual"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            df[worker_col].astype(str)
        )

        ax.set_ylabel("Execution Time (seconds)")
        ax.set_xlabel("Worker")
        ax.set_title("Predicted vs Actual Time for Unseen Task Size")
        ax.legend()

        ax.bar_label(
            predicted_bars,
            fmt="%.3f",
            padding=2,
            fontsize=8
        )

        ax.bar_label(
            actual_bars,
            fmt="%.3f",
            padding=2,
            fontsize=8
        )

        save_plot("11_unseen_task_size.png")

    else:
        print("Unseen-task columns not recognised.")

else:
    print("No unseen-task CSV found.")


# --------------------------------------------------
# 7. TASK EXECUTION DATASET: WORKER COMPARISON
# --------------------------------------------------

dataset_path = "data/task_execution_dataset.csv"

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)

    print_columns(
        df,
        "task_execution_dataset.csv"
    )

    worker_col = find_column(df, ["worker_id"])
    category_col = find_column(df, ["task_category"])
    execution_col = find_column(df, ["execution_time"])

    if worker_col and category_col and execution_col:

        category_order = ["small", "medium", "large"]

        df[category_col] = pd.Categorical(
            df[category_col].str.lower(),
            categories=category_order,
            ordered=True
        )

        grouped = (
            df.groupby(
                [category_col, worker_col],
                observed=False
            )[execution_col]
            .mean()
            .unstack()
            .reindex(category_order)
        )

        fig, ax = plt.subplots()

        grouped.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title(
            "Average Execution Time by Worker and Task Category"
        )

        ax.set_xlabel("Task Category")
        ax.set_ylabel("Average Execution Time (seconds)")
        ax.set_xticklabels(category_order, rotation=0)
        ax.legend(title="Worker")

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.3f",
                padding=2,
                fontsize=8
            )

        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

        save_plot("12_worker_performance.png")

    else:
        print("Dataset columns not recognised.")

else:
    print(f"Missing dataset: {dataset_path}")


# --------------------------------------------------
# FINISH
# --------------------------------------------------

print("\n======================================")
print("VISUALISATION GENERATION FINISHED")
print("======================================")
print("All available figures have been processed.")
