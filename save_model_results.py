
import os
import runpy

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != PROJECT_ROOT:
    os.chdir(PROJECT_ROOT)

runpy.run_path(
    "Machine_learning/train_models.py",
    run_name="__main__"
)
