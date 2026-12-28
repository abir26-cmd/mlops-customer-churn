import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import os
def prepare_data(data_path):
    """
    Charger et préparer le dataset Customer Churn.

    Parameters:
        data_path (str): Chemin du fichier CSV.

    Returns:
        X_train, X_test, y_train, y_test
    """

    # Vérifier si le fichier existe
    

    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"Fichier introuvable : {data_path}"
        )

    # Charger le dataset
    df = pd.read_csv(data_path)

    # Vérifier les colonnes nécessaires
    required_columns = [
        'RowNumber', 'CustomerId', 'Surname',
        'Geography', 'Gender', 'Exited'
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    if df.empty:
        raise ValueError("Le dataset est vide.")

    # Supprimer les colonnes inutiles
    df = df.drop(
        ['RowNumber', 'CustomerId', 'Surname', 'Geography'],
        axis=1
    )

    # Encoder Gender
    encoder = LabelEncoder()
    df['Gender'] = encoder.fit_transform(df['Gender'])

    # Séparer X et y
    X = df.drop('Exited', axis=1)
    y = df['Exited']

    # Vérifier les dimensions
    if len(X) != len(y):
        raise ValueError("X et y ont des dimensions différentes.")

    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=1
    )

    # Vérifier les sorties
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    return X_train, X_test, y_train, y_test
  

def train_model(X_train, y_train):
    """
    Créer et entraîner un modèle Random Forest.

    Parameters:
        X_train: Données d'entraînement.
        y_train: Valeurs cibles.

    Returns:
        model: Modèle entraîné.
    """

    # Vérifier que les données ne sont pas vides
    if X_train.empty or y_train.empty:
        raise ValueError("Les données d'entraînement sont vides.")

    # Vérifier le nombre de lignes
    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train ont des tailles différentes.")

    # Créer le modèle
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Entraîner le modèle
    model.fit(X_train, y_train)

    return model



def evaluate_model(model, X_test, y_test):
    """
    Évaluer les performances du modèle.

    Parameters:
        model: Modèle entraîné.
        X_test: Données de test.
        y_test: Valeurs réelles.

    Returns:
        accuracy: Accuracy du modèle.
        cm: Matrice de confusion.
    """

    if X_test.empty or y_test.empty:
        raise ValueError("Les données de test sont vides.")

    if len(X_test) != len(y_test):
        raise ValueError("X_test et y_test ont des tailles différentes.")

    # Prédictions
    y_pred = model.predict(X_test)

    # Calcul des performances
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("Accuracy :", accuracy)
    print("\nConfusion Matrix :")
    print(cm)
    print("\nClassification Report :")
    print(classification_report(y_test, y_pred))

    return accuracy, cm


def save_model(model, model_path):
    """
    Sauvegarder le modèle entraîné avec Joblib.
    """

    if model is None:
        raise ValueError("Aucun modèle à sauvegarder.")

    if not model_path:
        raise ValueError("Le chemin de sauvegarde est vide.")

    joblib.dump(model, model_path)

    print("Modèle sauvegardé avec succès !")


def load_model(model_path):
    """
    Charger un modèle sauvegardé.
    """

    import os

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    model = joblib.load(model_path)

    print("Modèle chargé avec succès !")

    return model

def load_model(model_path):
    """
    Charger un modèle Machine Learning sauvegardé.

    Parameters:
        model_path (str): Chemin du modèle sauvegardé.

    Returns:
        model: Modèle Machine Learning chargé.
    """
    model = joblib.load(model_path)
    print("Modèle chargé avec succès !")
    return model