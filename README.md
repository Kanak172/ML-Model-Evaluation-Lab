
# 📊 ML Model Evaluation Lab

A beginner-friendly machine learning project demonstrating an end-to-end binary classification workflow using the Telco Customer Churn dataset.

The project covers data preprocessing, model training, performance evaluation, and an interactive dashboard for comparing machine learning models.

## 🚀 Features

- **Dataset Loading & Preprocessing:** Handles missing values, numerical conversion, categorical encoding, and feature scaling.
- **Model Training:** Trains and compares Logistic Regression and Random Forest classifiers.
- **Performance Evaluation:** Calculates Accuracy, Precision, Recall, and F1-Score.
- **Confusion Matrices:** Visualizes correct and incorrect classification predictions.
- **Data Leakage Prevention:** Uses Scikit-learn Pipelines and stratified train-test splitting.
- **Interactive Dashboard:** Displays model comparisons and confusion matrix visualizations using Streamlit.
- **Automated Testing:** Checks pipeline execution, predictions, and evaluation metrics.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Version Control | Git and GitHub |

## 📁 Project Structure

```text
ML-Model-Evaluation-Lab/
│
├── .gitignore
│
├── .vscode/
│   └── settings.json
│
├── data/
│   └── churn.csv
│
├── DATASET.md
├── README.md
├── RESULTS.md
├── app.py
├── requirements.txt
├── test_model.py
└── train_model.py
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kanak172/ML-Model-Evaluation-Lab.git
cd ML-Model-Evaluation-Lab
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows Git Bash:**

```bash
source .venv/Scripts/activate
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## ▶️ Running the Project

### 1. Train and evaluate the models

```bash
python train_model.py
```

This trains both classification models and displays their evaluation metrics.

### 2. Run automated tests

```bash
python test_model.py
```

This checks whether the machine learning pipelines execute successfully and produce valid predictions and evaluation metrics.

### 3. Launch the interactive dashboard

```bash
python -m streamlit run app.py
```

After execution, open the local URL displayed in the terminal.

## 📈 Model Performance

Both models were evaluated using an 80-20 stratified train-test split.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% |
| Random Forest | 77.79% | 60.34% | 47.59% | 53.21% |

In this experiment, Logistic Regression achieved higher scores across all four reported evaluation metrics.

These results describe this particular dataset and evaluation split. They do not establish that one algorithm is always better than another.

For detailed evaluation results and confusion matrices, see [RESULTS.md](RESULTS.md).

## 📂 Dataset

This project uses the **Telco Customer Churn dataset** from IBM.

The dataset contains 7,043 customer records and 21 columns, including customer demographics, account information, subscribed services, and billing details.

The target variable is `Churn`, which indicates whether a customer has left the service.

**Original Dataset Source:** [IBM — Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

**Original CSV File:** [Telco-Customer-Churn.csv](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

The project's `data/churn.csv` file was compared with the CSV in the IBM repository and verified to be identical.

For complete dataset information, preprocessing details, and source verification, see [DATASET.md](DATASET.md).

## 🎯 Learning Objectives

- Understand an end-to-end machine learning classification workflow.
- Perform data cleaning and preprocessing.
- Handle missing numerical and categorical values.
- Apply feature scaling and categorical encoding.
- Use Scikit-learn Pipelines and ColumnTransformer.
- Understand stratified train-test splitting.
- Prevent preprocessing data leakage.
- Train and compare classification algorithms.
- Evaluate models using multiple performance metrics.
- Visualize model performance through an interactive dashboard.

## 👩‍💻 Author

**Kanak Kushwaha**

- GitHub: [Kanak172](https://github.com/Kanak172)
- LinkedIn: [Kanak Kushwaha](https://linkedin.com/in/kanak-k-8b9369343)
