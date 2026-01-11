# Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.0+-blue.svg)](https://pandas.pydata.org/)

This project implements a machine learning pipeline to predict customer churn for a Telco company using the Telco Customer Churn dataset. It demonstrates end-to-end ML workflow from data preprocessing to model training and evaluation.

## Features

- **Data Preprocessing**: Handles missing values, converts data types, and encodes categorical features.
- **ML Pipeline**: Uses scikit-learn pipelines for reproducible preprocessing and modeling.
- **Logistic Regression**: Trained to predict churn probability with evaluation metrics.
- **Modular Code**: Clean separation of data processing, modeling, and main execution.

## Project Structure

```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Telco customer churn dataset
├── src/
│   ├── data_processing.py  # Data loading and preprocessing
│   ├── model.py            # ML pipeline and model training
│   └── main.py             # Main entry point
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone or download the repository.
2. Navigate to the project directory:
   ```bash
   cd customer-churn-prediction
   ```
3. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Ensure the dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv` is in the `data/` directory.

2. Run the main script:
   ```bash
   python src/main.py
   ```

This will:
- Load and preprocess the data
- Train a logistic regression model
- Display model performance metrics
- Output sample predictions

## Data

The Telco Customer Churn dataset contains customer information and churn labels. Key features include:
- Demographic information (gender, age, etc.)
- Service subscriptions
- Billing information
- Churn status

### Preprocessing Steps
- Convert `TotalCharges` to numeric (handles empty strings)
- Identify numeric vs categorical features
- Impute missing values
- Scale/standardize numeric features
- Encode categorical variables

## Model Performance

The logistic regression model achieves reasonable accuracy on the churn prediction task. Performance metrics include:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

## Skills Demonstrated

- Data preprocessing and feature engineering
- Machine learning pipeline development
- Model evaluation and metrics interpretation
- Python best practices and code organization
- Working with real-world datasets

## Technologies Used

- **Python**: Core programming language
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms and pipelines
- **numpy**: Numerical computing

## Contributing

This is an educational project. Feel free to fork and experiment!

## License

This project is for educational purposes only.