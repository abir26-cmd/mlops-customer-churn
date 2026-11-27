"""Prefect workflows for the customer churn prediction project."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "classifier.joblib"
REQUIREMENTS_PATH = BASE_DIR.parent / "requirements.txt"

PYTHON_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# TASK 0: Retrieve project from GitHub
@task(name="Retrieve Project")
def retrieve_project_task():
    """Retrieve the latest project version from GitHub."""
    subprocess.run(
        ["git", "pull", "--ff-only", "origin", "master"],
        cwd=BASE_DIR.parent,
        check=True,
    )
    print("Project retrieved successfully from GitHub!")


# TASK 1: Install dependencies
@task(name="Install Dependencies")
def install_dependencies():
    """Install project dependencies."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)],
        check=True,
    )
    print("Dependencies installed successfully!")


# TASK 2: Prepare data
@task(name="Prepare Data")
def prepare_data_task():
    """Prepare and split the customer churn dataset."""
    return prepare_data(str(DATA_PATH))


# TASK 3: Train model
@task(name="Train Model")
def train_model_task(data):
    """Train the Random Forest model."""
    x_train, _, y_train, _ = data
    model = train_model(x_train, y_train)
    return model


# TASK 4: Save model
@task(name="Save Model")
def save_model_task(model):
    """Save the trained model."""
    save_model(model, str(MODEL_PATH))


# TASK 5: Load model
@task(name="Load Model")
def load_model_task():
    """Load the previously saved model."""
    return load_model(str(MODEL_PATH))


# TASK 6: Evaluate model
@task(name="Evaluate Model")
def evaluate_model_task(model, data):
    """Evaluate the model using the test dataset."""
    _, x_test, _, y_test = data
    return evaluate_model(model, x_test, y_test)


# TASK 7: Format code
@task(name="Format Code")
def format_code_task():
    """Format Python files using Black."""
    subprocess.run(
        [sys.executable, "-m", "black", *PYTHON_FILES],
        cwd=BASE_DIR,
        check=True,
    )


# TASK 8: Check code quality
@task(name="Code Quality Check")
def quality_check_task():
    """Analyze Python code quality using Pylint."""
    subprocess.run(
        [sys.executable, "-m", "pylint", *PYTHON_FILES],
        cwd=BASE_DIR,
        check=True,
    )


# TASK 9: Check code security
@task(name="Security Check")
def security_check_task():
    """Scan Python files using Bandit."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            "--exit-zero",
            *PYTHON_FILES,
        ],
        cwd=BASE_DIR,
        check=True,
    )


# TASK 10: Run unit tests
@task(name="Run Unit Tests")
def run_tests_task():
    """Execute unit tests using Pytest."""
    subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=BASE_DIR,
        check=True,
    )


# FLOW 1: Code verification
@flow(name="code")
def code_flow():
    """Execute formatting, quality, security, and unit tests."""
    format_code_task()
    quality_check_task()
    security_check_task()
    run_tests_task()


# FLOW 2: Complete pipeline
@flow(name="all")
def all_flow():
    """Execute code checks and the complete ML pipeline."""
    retrieve_project_task()
    install_dependencies()
    code_flow()

    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model)
    evaluate_model_task(model, data)


# FLOW 3: Training
@flow(name="train")
def train_flow():
    """Execute the model training workflow."""
    data = prepare_data_task()
    train_model_task(data)
    print("Training completed successfully!")


# FLOW 4: Evaluation
@flow(name="evaluate")
def evaluate_flow():
    """Execute the model evaluation workflow."""
    data = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, data)


# Main execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code"],
        default="all",
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()
