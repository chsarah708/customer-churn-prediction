"""
Main Module

This is the entry point for the Customer Churn Prediction application.
It loads data, preprocesses it, trains the model, and makes predictions.
"""

import pandas as pd
import warnings
from data_processing import load_data, preprocess_data, get_feature_types, split_data
from model import create_preprocessor, create_pipeline, train_model, predict

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def main():
    """
    Main function to run the churn prediction pipeline.
    """
    # Filepath to the dataset (in the data folder at repo root)
    filepath = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

    # Load and preprocess data
    df = load_data(filepath)
    X, y = preprocess_data(df)
    numeric_features, categorical_features = get_feature_types(X)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Create and train model
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    pipeline = create_pipeline(preprocessor)
    trained_pipeline = train_model(pipeline, X_train, y_train)

    # Predict on test set
    pred_test, prob_test = predict(trained_pipeline, X_test)

    print("Model trained successfully!")
    print(f"Sample test prediction: {'Yes' if pred_test[0] else 'No'}")
    print(f"Sample test probability: {prob_test[0]:.2%}")

    # Test with new customer data
    new_data = pd.DataFrame([{
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 24,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 2000.0
    }])

    pred_new, prob_new = predict(trained_pipeline, new_data)

    print(f"New customer prediction: {'Yes' if pred_new[0] else 'No'}")
    print(f"New customer churn probability: {prob_new[0]:.2%}")


if __name__ == "__main__":
    main()