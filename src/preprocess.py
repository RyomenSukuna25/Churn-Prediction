# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    """Load Telco CSV and do basic cleaning."""
    df = pd.read_csv(path)

    # Fix TotalCharges (has spaces for new customers)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Drop customerID — not a feature
    df.drop(columns=['customerID'], inplace=True, errors='ignore')

    # Binary target
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)

    return df


def encode_features(df: pd.DataFrame):
    """Label-encode all object columns except target."""
    df = df.copy()
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    return df


def get_splits(df: pd.DataFrame, target='Churn', test_size=0.2, seed=42):
    """Return X_train, X_test, y_train, y_test."""
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)
