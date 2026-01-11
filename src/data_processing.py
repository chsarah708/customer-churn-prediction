"""
Data Processing Module

This module handles loading and preprocessing of the Telco Customer Churn dataset.
It includes data cleaning, feature engineering, and splitting into train/test sets.
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset from CSV file.

    Args:
        filepath (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    df = pd.read_csv(filepath)
    return df


def preprocess_data(df: pd.DataFrame) -> tuple:
    """
    Preprocess the dataset: convert TotalCharges to numeric, drop unnecessary columns,
    map target variable, and split into features and target.

    Args:
        df (pd.DataFrame): Raw dataframe.

    Returns:
        tuple: (X, y) where X is features, y is target.
    """
    # Convert TotalCharges to numeric, handling empty strings
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Drop customerID as it's not useful for prediction
    X = df.drop(columns=["Churn", "customerID"])

    # Map target to binary: No -> 0, Yes -> 1
    y = df["Churn"].map({"No": 0, "Yes": 1})

    return X, y


def get_feature_types(X: pd.DataFrame) -> tuple:
    """
    Identify numeric and categorical features based on data types.

    Args:
        X (pd.DataFrame): Feature dataframe.

    Returns:
        tuple: (numeric_features, categorical_features) lists.
    """
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    return numeric_features, categorical_features


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Split the data into training and testing sets with stratification.

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target.
        test_size (float): Proportion of test set.
        random_state (int): Random seed.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test