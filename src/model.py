"""
Model Module

This module defines the machine learning pipeline for customer churn prediction.
It includes preprocessing steps and the classifier.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression


def create_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """
    Create a preprocessor that handles numeric and categorical features.

    Numeric: Impute with median, then standardize.
    Categorical: Impute with 'missing', then one-hot encode.

    Args:
        numeric_features (list): List of numeric column names.
        categorical_features (list): List of categorical column names.

    Returns:
        ColumnTransformer: Configured preprocessor.
    """
    # Preprocessing for numeric data
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Preprocessing for categorical data
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def create_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    """
    Create the full ML pipeline with preprocessor and classifier.

    Args:
        preprocessor (ColumnTransformer): The preprocessing step.

    Returns:
        Pipeline: Complete ML pipeline.
    """
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    return pipeline


def train_model(pipeline: Pipeline, X_train, y_train):
    """
    Train the ML pipeline on the training data.

    Args:
        pipeline (Pipeline): The ML pipeline.
        X_train: Training features.
        y_train: Training target.

    Returns:
        Pipeline: Trained pipeline.
    """
    pipeline.fit(X_train, y_train)
    return pipeline


def predict(pipeline: Pipeline, X):
    """
    Make predictions using the trained pipeline.

    Args:
        pipeline (Pipeline): Trained pipeline.
        X: Input features.

    Returns:
        tuple: (predictions, probabilities)
    """
    pred = pipeline.predict(X)
    prob = pipeline.predict_proba(X)[:, 1]
    return pred, prob