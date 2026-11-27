
"""Unit tests for the customer churn model pipeline."""

import pandas as pd

from model_pipeline import train_model, evaluate_model


def test_train_model():
    """Check that the model can be trained successfully."""
    x_train = pd.DataFrame({
        "Age": [20, 25, 40, 45],
        "Balance": [1000, 1500, 5000, 6000],
    })

    y_train = [0, 0, 1, 1]

    model = train_model(x_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    """Check that model evaluation returns a valid accuracy."""
    x_train = pd.DataFrame({
        "Age": [20, 25, 40, 45],
        "Balance": [1000, 1500, 5000, 6000],
    })

    y_train = [0, 0, 1, 1]

    x_test = pd.DataFrame({
        "Age": [22, 42],
        "Balance": [1200, 5500],
    })

    y_test = [0, 1]

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_test, y_test)

    assert isinstance(accuracy, float)
    assert 0 <= accuracy <= 1
