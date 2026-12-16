# 📊 ML Model Evaluation Lab

An intermediate machine learning project demonstrating an end-to-end classification workflow, including data preprocessing, model training, performance evaluation, and interactive visualization.

## 🚀 Features

- **Dataset Loading & Preprocessing:** Handles missing values, numerical conversion, categorical encoding, and feature scaling.
- **Model Training:** Trains and compares Logistic Regression and Random Forest classifiers.
- **Performance Evaluation:** Measures Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
- **Data Leakage Prevention:** Uses Scikit-learn Pipelines and stratified train-test splitting.
- **Interactive Dashboard:** Provides model comparisons and confusion matrix visualizations through Streamlit.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Version Control | Git and GitHub |

## 📁 Project Structure

```text
ML-Model-Evaluation-Lab/
│
├── data/
│   └── churn.csv
│
├── app.py
├── train_model.py
├── test_model.py
├── requirements.txt
├── README.md
├── DATASET.md
└── RESULTS.md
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

### 3. Activate the environment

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

### Train and evaluate models

```bash
python train_model.py
```

### Run automated tests

```bash
python test_model.py
```

### Launch the interactive dashboard

```bash
python -m streamlit run app.py
```

## 📈 Model Performance

Both models were evaluated using an 80-20 stratified train-test split.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% |
| Random Forest | 77.79% | 60.34% | 47.59% | 53.21% |

Logistic Regression achieved better results across all four evaluation metrics in this experiment.

For detailed evaluation results and confusion matrices, see [RESULTS.md](RESULTS.md).

## 📂 Dataset

This project uses the **Telco Customer Churn** dataset.

The dataset contains customer information used to build classification models that predict whether a customer is likely to leave a telecommunications service.

For dataset details and preprocessing information, see [DATASET.md](DATASET.md).

## 🎯 Project Objective

The objective is to understand and implement a complete machine learning evaluation workflow while comparing classification models using multiple performance metrics and an interactive dashboard.

## 👩‍💻 Author

**Kanak Kushwaha**

- GitHub: [Kanak172](https://github.com/Kanak172)
