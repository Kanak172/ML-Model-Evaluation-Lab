
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


st.set_page_config(
    page_title="ML Model Evaluation Lab",
    layout="wide"
)

st.title("📊 ML Model Evaluation Lab")
st.markdown(
    "Comparing Machine Learning Models for Customer Churn Prediction"
)


@st.cache_resource
def load_and_train_models():

    print("Loading dataset...")

    df = pd.read_csv("data/churn.csv")
    original_shape = df.shape

    # Remove customer ID
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )

    # Encode target variable
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    df = df.dropna(subset=["Churn"])

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    # Identify feature types
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            random_state=42
        )
    }

    results = {}

    for name, model in models.items():

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "cm": confusion_matrix(y_test, y_pred)
        }

    return results, original_shape


with st.spinner("Training models and loading metrics..."):
    results, shape = load_and_train_models()


# Dataset information
st.sidebar.header("Dataset Info")
st.sidebar.write(
    f"Dataset Shape: {shape[0]} rows, {shape[1]} columns"
)


# Model performance comparison
st.subheader("🏆 Model Performance Comparison")

metrics_df = pd.DataFrame({
    name: [
        res["accuracy"],
        res["precision"],
        res["recall"],
        res["f1"]
    ]
    for name, res in results.items()
}, index=[
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
])

st.dataframe(
    metrics_df.style.format("{:.4f}").highlight_max(
        axis=1, color="lightgreen"
    ),
    use_container_width=True
)


# Confusion matrices
st.subheader("📉 Confusion Matrices")

cols = st.columns(len(results))

for i, (name, res) in enumerate(results.items()):

    with cols[i]:

        st.markdown(f"**{name}**")

        fig, ax = plt.subplots(figsize=(4, 3))

        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticklabels(["No Churn", "Churn"])
        ax.set_yticklabels(["No Churn", "Churn"])

        st.pyplot(fig)
        plt.close(fig)
