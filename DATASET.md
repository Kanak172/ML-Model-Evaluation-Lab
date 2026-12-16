
# 📂 Dataset Documentation

## 1. Dataset Overview

This project uses the **Telco Customer Churn Dataset**, which contains customer information from a telecommunications service provider.

The dataset is used to train and evaluate machine learning classification models that predict whether a customer is likely to leave the service.

| Property | Details |
|---|---|
| Dataset File | `data/churn.csv` |
| Total Records | 7,043 |
| Total Columns | 21 |
| Target Variable | `Churn` |
| Problem Type | Binary Classification |
| Prediction Classes | Yes (1), No (0) |

## 2. Dataset Features

The dataset contains information about customers across several categories.

| Feature Category | Description |
|---|---|
| Customer Demographics | Gender, Senior Citizen, Partner, Dependents |
| Account Information | Tenure, Contract, Payment Method, Paperless Billing |
| Services | Phone Service, Internet Service, Online Security, Tech Support |
| Charges | Monthly Charges and Total Charges |
| Customer Identifier | customerID |

The `customerID` column uniquely identifies customers. It is removed before training because it is an identifier rather than a meaningful predictive feature.

## 3. Target Variable

The target variable is `Churn`.

It indicates whether a customer has left the telecommunications service.

| Original Value | Encoded Value |
|---|---:|
| Yes | 1 |
| No | 0 |

The target is converted into numerical values so that classification algorithms can process it.

## 4. Data Preprocessing

The following preprocessing operations are performed:

1. **Remove Customer Identifier:** Removes `customerID` because it is not used as a predictive feature.
2. **Numerical Conversion:** Converts `TotalCharges` into numeric values. Invalid or empty entries are treated as missing values.
3. **Target Normalization:** Removes unnecessary whitespace and converts target labels to lowercase before mapping them to binary values.
4. **Missing Target Handling:** Removes rows where the target variable cannot be mapped to a valid class.
5. **Numerical Imputation:** Fills missing numerical values using the median.
6. **Categorical Imputation:** Fills missing categorical values using the most frequent value.
7. **Feature Scaling:** Uses `StandardScaler` to standardize numerical features.
8. **Categorical Encoding:** Uses `OneHotEncoder` with `handle_unknown="ignore"` to transform categorical features into numerical representations.

## 5. Train-Test Split

The dataset is divided into training and testing subsets using:

- Test size: 20%
- Training size: 80%
- Random state: 42
- Stratification: Enabled

Stratification helps preserve the distribution of the target classes across both subsets.

## 6. Data Leakage Prevention

The project uses Scikit-learn `Pipeline` and `ColumnTransformer` to combine preprocessing and model training.

The preprocessing transformations are fitted on the training data and then applied to the testing data.

This prevents the test dataset from influencing the preprocessing parameters learned during model training.

## 7. Models Used

Two classification algorithms are implemented:

### Logistic Regression

A linear classification algorithm used to predict the probability of a customer belonging to a particular class.

### Random Forest

An ensemble learning algorithm that combines multiple decision trees to make classification predictions.

Both models are evaluated using the same train-test split.

## 8. Evaluation Metrics

The models are evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correct predictions |
| Precision | Measures how many predicted positive cases are actually positive |
| Recall | Measures how many actual positive cases are correctly identified |
| F1-Score | Combines precision and recall into a single metric |
| Confusion Matrix | Displays correct and incorrect predictions by class |

## 9. Files Using the Dataset

| File | Purpose |
|---|---|
| `train_model.py` | Trains and evaluates the classification models |
| `test_model.py` | Tests the machine learning pipeline |
| `app.py` | Displays model performance through a Streamlit dashboard |

## 10. Dataset Source and Attribution

The dataset is commonly distributed as the IBM Telco Customer Churn sample dataset.

**Important:** Confirm the original download source and applicable usage terms for the exact CSV included in this repository. Add the verified source URL and attribution here before presenting the dataset provenance as confirmed.

## 11. Project Objective

The dataset supports the project's objective of understanding a machine learning classification workflow and comparing the performance of different classification algorithms for customer churn prediction.
