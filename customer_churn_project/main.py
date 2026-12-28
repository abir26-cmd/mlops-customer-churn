import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def main():

    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction Pipeline"
    )

    parser.add_argument(
        "--data",
        default="data/Churn_Modelling.csv",
        help="Chemin du dataset"
    )

    parser.add_argument(
        "--model",
        default="classifier.joblib",
        help="Chemin du modèle sauvegardé"
    )

    parser.add_argument(
        "--mode",
        choices=["train", "predict"],
        default="train",
        help="Mode d'exécution"
    )

    args = parser.parse_args()

    if args.mode == "train":

        X_train, X_test, y_train, y_test = prepare_data(args.data)

        model = train_model(X_train, y_train)

        evaluate_model(model, X_test, y_test)

        save_model(model, args.model)

    elif args.mode == "predict":

        X_train, X_test, y_train, y_test = prepare_data(args.data)

        model = load_model(args.model)

        predictions = model.predict(X_test)

        print("Nombre de prédictions :", len(predictions))


if __name__ == "__main__":
    main()