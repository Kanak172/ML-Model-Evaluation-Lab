# Dataset Documentation

## 1. Dataset Overview

This project uses the **IBM Telco Customer Churn Dataset**.

The dataset contains customer information from a telecommunications company and is used to predict whether a customer will leave the company.

- **Total records:** 7,043
- **Total columns:** 21
- **Target column:** `Churn`
- **Problem type:** Binary Classification

## 2. Dataset Features

The dataset contains customer information in the following categories:

- **Customer Information:** Customer ID, gender, senior citizen status, partner, and dependents.
- **Account Information:** Tenure, contract type, payment method, and billing preferences.
- **Services:** Phone service, internet service, online security, streaming services, and other subscribed services.
- **Charges:** Monthly charges and total charges.

## 3. Target Variable

The target column is `Churn`.

It indicates whether a customer has left the company.

- `Yes` = 1
- `No` = 0

This makes the problem suitable for binary classification.

## 4. Data Preprocessing

The following preprocessing steps are performed:

1. Remove the `customerID` column because it is an identifier rather than a useful predictive feature.
2. Convert `TotalCharges` into numeric format.
3. Handle blank or invalid numeric values as missing values.
4. Convert the target column into binary values.
5. Separate numerical and categorical features.
6. Handle missing numerical values using median imputation.
7. Handle missing categorical values using most-frequent-value imputation.
8. Apply `StandardScaler` to numerical features.
9. Apply `OneHotEncoder` to categorical features.

## 5. Train-Test Split

The dataset is divided into:

- **Training data:** 80%
- **Testing data:** 20%

The split uses:

- `random_state=42`
- `stratify=y`

Stratification helps maintain the target-class distribution in both sets.

## 6. Data Leakage Prevention

The project uses Scikit-learn Pipelines and ColumnTransformer.

Preprocessing steps are fitted using training data and then applied to testing data. This helps prevent information from the test set from leaking into model training.

## 7. Machine Learning Models

Two classification algorithms are trained and compared:

### Logistic Regression

A classification algorithm that estimates the probability of a customer leaving the company.

### Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to make predictions.

## 8. Model Evaluation Metrics

The models are evaluated using the following metrics:

- **Accuracy:** Percentage of all predictions that are correct.
- **Precision:** Percentage of predicted churn customers who actually churned.
- **Recall:** Percentage of actual churn customers correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for both classes.

## 9. Project Files Using the Dataset

The dataset is used by:

- `train_model.py` — Loads the dataset, preprocesses data, trains models, and evaluates performance.
- `test_model.py` — Checks whether the model pipelines can process data and generate valid predictions.
- `app.py` — Loads the dataset and displays the interactive Streamlit dashboard.

## 10. Dataset Source and Attribution

**Dataset name:** IBM Telco Customer Churn Dataset

**Original source repository:**  
https://github.com/IBM/telco-customer-churn-on-icp4d

**Source dataset file:**  
`data/Telco-Customer-Churn.csv`

**Direct dataset link:**  
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The dataset in this project is based on the IBM Telco Customer Churn dataset.

The original source repository is credited for dataset attribution. Refer to the source repository for its applicable terms of use.