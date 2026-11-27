"""Machine learning functions for customer churn prediction."""

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(data_filename="Churn_Modelling.csv"):
    """Load, preprocess, and split the customer churn dataset."""
    df = pd.read_csv(data_filename)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    columns_to_drop = ["Surname", "Geography"]
    df = df.drop(columns=columns_to_drop)

    x = df.drop("Exited", axis=1)
    y = df["Exited"]

    x = x.drop(columns=["RowNumber", "CustomerId"])

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """Train a Random Forest classification model."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):
    """Evaluate model performance using classification metrics."""
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy * 100, "%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return accuracy


def save_model(model, filename="classifier.joblib"):
    """Save the trained model to a file."""
    joblib.dump(model, filename)
    print("Model saved successfully!")


def load_model(filename="classifier.joblib"):
    """Load a previously saved model from a file."""
    model = joblib.load(filename)
    print("Model loaded successfully!")

    return model
