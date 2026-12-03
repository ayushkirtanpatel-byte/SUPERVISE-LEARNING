
"""Helper functions shared by the Streamlit app."""

import os
import json
import numpy as np
import pandas as pd
import joblib

# Get the directory where this utils.py file is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# Categorical columns
CATEGORIES = {
    'gender': ['Female', 'Male', 'Other'],
    'region': ['Central', 'East', 'North', 'South', 'West', 'Unknown'],
    'employment_type': [
        'Salaried',
        'Self-Employed',
        'Unemployed',
        'Retired',
        'Student',
        'Unknown'
    ],
}

RS = 42


# --------------------------------------------------
# 1. BUILD FEATURE ROW
# --------------------------------------------------

def build_feature_row(inputs: dict, columns: list) -> pd.DataFrame:
    """Convert customer inputs into the model's expected feature format."""

    row = {}

    for col in columns:
        matched = False

        for cat in CATEGORIES:
            if col.startswith(cat + '_'):
                row[col] = int(
                    inputs[cat] == col[len(cat) + 1:]
                )
                matched = True
                break

        if not matched:
            row[col] = inputs[col]

    return pd.DataFrame([row], columns=columns)


# --------------------------------------------------
# 2. PREDICT PROBABILITY
# --------------------------------------------------

def predict_probability(artifact: dict, inputs: dict) -> float:
    """Predict the probability of a customer being high risk."""

    X = build_feature_row(inputs, artifact['columns'])

    X = artifact['scaler'].transform(X)

    X = artifact['imputer'].transform(X)

    probability = artifact['model'].predict_proba(X)[0, 1]

    return float(probability)


# --------------------------------------------------
# 3. FALLBACK MODEL TRAINING
# --------------------------------------------------

def fit_fallback(
    csv_path=None,
    config_path=None
) -> dict:
    """
    Train Logistic Regression + SMOTE
    if model.pkl cannot be loaded.
    """

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import KNNImputer
    from sklearn.linear_model import LogisticRegression
    from imblearn.over_sampling import SMOTE

    # Correct file paths
    if csv_path is None:
        csv_path = os.path.join(
            BASE_DIR,
            "DATA",
            "Risk_Alert_Classifier_Dataset_4600.csv"
        )
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(BASE_DIR, csv_path)

    if config_path is None:
        config_path = os.path.join(
            BASE_DIR,
            "results",
            "final_config.json"
        )
    elif not os.path.isabs(config_path):
        config_path = os.path.join(BASE_DIR, config_path)

    # Check whether files exist
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    # Load configuration
    with open(config_path, 'r') as file:
        cfg = json.load(file)

    # Load dataset
    df = pd.read_csv(csv_path)

    # Feature engineering
    df['last_transaction_date'] = pd.to_datetime(
        df['last_transaction_date']
    )

    df['days_since_last_txn'] = (
        df['last_transaction_date'].max()
        - df['last_transaction_date']
    ).dt.days

    # Separate target and features
    y = df['risk_status']

    X = df.drop(
        columns=[
            'risk_status',
            'customer_id',
            'last_transaction_date'
        ]
    )

    # Handle categorical missing values
    cats = list(CATEGORIES)

    X[cats] = X[cats].fillna('Unknown')

    # One-hot encoding
    X = pd.get_dummies(
        X,
        columns=cats,
        drop_first=True,
        dtype=int
    )

    # Train-test split
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RS
    )

    # Feature scaling
    scaler = StandardScaler()

    Xs = scaler.fit_transform(X_train)

    # Missing value imputation
    imputer = KNNImputer(n_neighbors=5)

    Xi = imputer.fit_transform(Xs)

    # Handle class imbalance
    smote = SMOTE(random_state=RS)

    Xr, yr = smote.fit_resample(
        Xi,
        y_train.values
    )

    # Train Logistic Regression model
    model = LogisticRegression(
        max_iter=1000,
        random_state=RS
    )

    model.fit(Xr, yr)

    # Return trained artifact
    return {
        'model': model,
        'scaler': scaler,
        'imputer': imputer,
        'columns': X.columns.tolist(),
        'threshold': cfg['threshold'],
        'ref_date': cfg['ref_date'],
        'model_name': 'Logistic + SMOTE (re-trained)'
    }


# --------------------------------------------------
# 4. LOAD MODEL ARTIFACT
# --------------------------------------------------

def load_artifact() -> dict:
    """
    Load saved model.pkl.
    If loading fails, train the fallback model.
    """

    model_path = os.path.join(
        BASE_DIR,
        "model.pkl"
    )

    try:
        artifact = joblib.load(model_path)

        return artifact

    except Exception as e:

        print(f"Model loading failed: {e}")

        print("Starting fallback model training...")

        return fit_fallback()
