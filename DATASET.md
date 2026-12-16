# 📂 Dataset Documentation

## 1. Dataset Overview

This project uses the **Telco Customer Churn Dataset**, which contains customer information from a telecommunications service provider.

The dataset is used to train and evaluate machine learning classification models that predict whether a customer will leave the service.

- **Dataset File:** `data/churn.csv`
- **Total Records:** 7,043
- **Total Columns:** 21
- **Target Variable:** `Churn`
- **Problem Type:** Binary Classification

## 2. Dataset Features

The dataset contains information about customers, including:

| Feature Category | Description |
|---|---|
| Customer Demographics | Gender, Senior Citizen, Partner, Dependents |
| Account Information | Tenure, Contract, Payment Method, Paperless Billing |
| Services | Phone Service, Internet Service, Online Security, Tech Support |
| Charges | Monthly Charges and Total Charges |
| Customer Identifier | customerID |

## 3. Target Variable

The target variable is `Churn`, which indicates whether a customer has left the service.

It is converted into binary values during preprocessing:

| Original Value | Encoded Value |
|---|---:|
| Yes | 1 |
| No | 0 |

This allows the classification models to work with numerical target labels.

## 4. Data Preprocessing

The following preprocessing operations are performed before model training:

1. **Remove Customer Identifier:** The `customerID` column is removed because it is an identifier rather than a meaningful predictive feature.
2. **Numerical Conversion:** The `TotalCharges` column is converted into numeric values. Invalid or empty entries are treated as missing values.
3. **Target Encoding:** The `Churn` column is converted into binary values.
4. **Missing Target Handling:** Rows with missing target values are removed.
5. **Numerical Imputation:** Missing numerical values are filled using the median.
6. **Categorical Imputation:** Missing categorical values are filled using the most frequent value.
7. **Feature Scaling:** Numerical features are standardized using `StandardScaler`.
8. **Categorical Encoding:** Categorical features are transformed using `OneHotEncoder` with `handle_unknown="ignore"`.

## 5. Data Leakage Prevention

The project uses Scikit-learn Pipelines and a `ColumnTransformer` to organize preprocessing and model training.

The dataset is divided using a stratified 80-20 train-test split with `random_state=42`.

Preprocessing transformations are fitted on the training data and then applied to the test data. This helps prevent information from the test set from leaking into model training.

## 6. Purpose of the Dataset

The dataset supports the project's objective of comparing classification algorithms and evaluating their ability to identify customer churn.

It is used by:

- `train_model.py` for model training and evaluation.
- `test_model.py` for automated pipeline testing.
- `app.py` for the interactive Streamlit dashboard.

