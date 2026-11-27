"""Main script for the customer churn prediction application."""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Execute the selected machine learning action."""
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Pipeline")

    parser.add_argument("--action", choices=["train", "evaluate"], default="train")
    parser.add_argument("--data", default="Churn_Modelling.csv")

    args = parser.parse_args()

    if args.action == "train":
        print("Preparing data...")

        x_train, x_test, y_train, y_test = prepare_data(args.data)

        print("Training model...")
        model = train_model(x_train, y_train)

        print("Evaluating model...")
        evaluate_model(model, x_test, y_test)

        print("Saving model...")
        save_model(model)

    elif args.action == "evaluate":
        _, x_test, _, y_test = prepare_data(args.data)

        model = load_model()
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
