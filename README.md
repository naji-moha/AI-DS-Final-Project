# Machine Learning-Based Distributed Task Scheduling

## Project Overview

This project develops a machine learning-based task scheduling system for a simulated distributed computing environment.

The system uses a **Gradient Boosting Regressor** to predict task execution times across multiple workers. Based on these predictions, the scheduler selects the worker expected to complete each task most efficiently.

The main objective is to investigate whether machine learning-based worker selection can improve scheduling performance compared with traditional scheduling algorithms.

## Objectives

- Develop a machine learning model to predict task execution time.
- Simulate a distributed computing environment with workers of different processing speeds.
- Implement an ML-based scheduling algorithm.
- Compare the ML scheduler against Round Robin and Least-Loaded scheduling.
- Evaluate scheduling performance under different experimental conditions.

## System Architecture

The system consists of three main components:

1. **Task Generator:** Produces tasks with different computational sizes.
2. **Machine Learning Model:** Predicts the execution time of tasks on available workers.
3. **Scheduler and Workers:** Selects workers based on predicted completion time and executes assigned tasks.

### Worker Configuration

The simulation uses three workers with different speed factors:

| Worker | Speed Factor | Processing Speed |
|---|---:|---|
| Worker 1 | 1.00 | Fastest |
| Worker 2 | 0.65 | Medium |
| Worker 3 | 0.35 | Slowest |

## Machine Learning Approach

This project uses supervised machine learning for regression.

**Algorithm:** Gradient Boosting Regressor

**Input Features:**
- Task size
- Worker speed
- Worker ID
- Task category

**Target Variable:**
- Execution time

The model learns the relationship between task characteristics, worker characteristics, and execution time.

The scheduler predicts execution time for each available worker and selects the worker with the lowest estimated finish time, considering its current workload.

## Scheduling Algorithms

Three scheduling approaches are evaluated:

- **Round Robin:** Assigns tasks to workers sequentially.
- **Least-Loaded:** Assigns tasks to the worker with the lowest current workload.
- **ML-Based Scheduler:** Uses predicted execution times and current worker loads to select a worker.

## Experiments

The project includes several experiments to evaluate system performance:

| Experiment | Purpose |
|---|---|
| Scheduling Comparison | Compares ML scheduling with traditional algorithms |
| Prediction Noise | Evaluates the effect of prediction errors on scheduling performance |
| Failure Recovery | Simulates worker unavailability and recovery |
| Performance Drift | Evaluates scheduling when worker processing speed changes |
| Unseen Task Testing | Tests model predictions on task sizes outside the training range |

## Performance Metrics

The system evaluates performance using:

- **Makespan:** Total time required to complete all tasks.
- **Throughput:** Number of completed tasks per unit of time.
- **Execution Time:** Time taken by a worker to execute a task.
- **Waiting Time:** Time a task spends waiting before execution.
- **MAE:** Mean Absolute Error for prediction accuracy.
- **RMSE:** Root Mean Squared Error for prediction accuracy.
- **R² Score:** Measures how well the regression model explains variation in execution time.

## Project Structure

```text
AI-DS-Final-Project/
│
├── Dataset creation/
│   ├── generate_dataset.py
│   └── inspect_dataset.py
│
├── Machine learning/
│   ├── train_models.py
│   ├── train_and_save_model.py
│   └── inspect_model.py
│
├── data/
│   └── task_execution_dataset.csv
│
├── models/
│   └── gradient_boosting_model.pkl
│
├── workers/
│   └── worker.py
│
├── scheduling_system/
│   ├── scheduler.py
│   ├── baseline_schedulers.py
│   ├── compare_schedulers.py
│   └── run_experiments.py
│
├── experiments/
│   ├── prediction_noise_experiment.py
│   ├── failure_recovery_experiment.py
│   ├── performance_drift_experiment.py
│   ├── repeat_experiments.py
│   ├── repeat_performance_drift.py
│   └── test_unseen_task.py
│
├── results/
│   └── Experiment result CSV files
│
└── save_model_results.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/naji-moha/AI-DS-Final-Project.git
cd AI-DS-Final-Project
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

For macOS and Linux:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install pandas scikit-learn joblib
```

## Running the Project

Run commands from the project root directory.

### Generate the dataset

```bash
python "Dataset creation/generate_dataset.py"
```

### Train and save the machine learning model

```bash
python "Machine learning/train_and_save_model.py"
```

### Compare scheduling algorithms

```bash
python -m scheduling_system.compare_schedulers
```

### Run repeated scheduling experiments

```bash
python -m experiments.repeat_experiments
```

### Run prediction noise experiments

```bash
python -m experiments.prediction_noise_experiment
```

### Run failure recovery experiments

```bash
python -m experiments.failure_recovery_experiment
```

### Run performance drift experiments

```bash
python -m experiments.performance_drift_experiment
```

### Test unseen task sizes

```bash
python -m experiments.test_unseen_task
```

Experiment results are stored in the `results/` directory.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- Machine Learning
- Distributed Computing Simulation

## Limitations

- The distributed computing environment is simulated locally rather than deployed across multiple physical machines.
- The dataset is synthetically generated.
- Worker failures and performance changes are simulated.
- Model predictions may be less accurate for task sizes outside the training range.

## Future Improvements

- Expand the training dataset with more task sizes and worker configurations.
- Investigate additional machine learning algorithms.
- Improve prediction accuracy for unseen tasks.
- Implement real distributed execution across multiple machines.
- Introduce dynamic model retraining when worker performance changes.

## Author

**Najma Mohamed**

GitHub: [@naji-moha](https://github.com/naji-moha)

