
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
    page_icon="📊",
    layout="wide"
)

st.title("📊 ML Model Evaluation Lab")

st.markdown(
    """
    Compare machine learning models for **customer churn prediction**.

    This dashboard trains Logistic Regression and Random Forest
    classifiers and compares their performance using evaluation metrics
    and confusion matrices.
    """
)


@st.cache_resource
def load_and_train_models():

    # Load dataset
    df = pd.read_csv("data/churn.csv")
    original_shape = df.shape

    # Validate required target column
    if "Churn" not in df.columns:
        raise ValueError("The dataset must contain a 'Churn' column.")

    # Remove customer ID
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Normalize and encode target variable
    df["Churn"] = (
        df["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "yes": 1,
            "no": 0
        })
    )

    # Remove rows with invalid target values
    df = df.dropna(subset=["Churn"])

    if df.empty:
        raise ValueError("No valid target labels were found.")

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "The target variable must contain both binary classes."
        )

    # Identify feature types
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category"]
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

    # Stratified train-test split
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

    # Train and evaluate each model
    for name, model in models.items():

        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "cm": confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )
        }

    return results, original_shape, len(df)


try:
    with st.spinner("Training models and calculating metrics..."):
        results, dataset_shape, processed_rows = load_and_train_models()

except (FileNotFoundError, ValueError) as error:
    st.error(f"Unable to process the dataset: {error}")
    st.stop()


# Dataset information
st.sidebar.header("📂 Dataset Information")

st.sidebar.metric(
    "Original Records",
    dataset_shape[0]
)

st.sidebar.metric(
    "Original Columns",
    dataset_shape[1]
)

st.sidebar.metric(
    "Rows Used for Training",
    processed_rows
)

st.sidebar.caption(
    "The training rows exclude records with invalid target labels."
)


# Model performance comparison
st.subheader("🏆 Model Performance Comparison")

metrics_df = pd.DataFrame(
    {
        name: [
            res["accuracy"],
            res["precision"],
            res["recall"],
            res["f1"]
        ]
        for name, res in results.items()
    },
    index=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]
)

st.dataframe(
    metrics_df.style.format("{:.4f}").highlight_max(
        axis=1,
        color="lightgreen"
    ),
    use_container_width=True
)


# Best model based on accuracy
best_model = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

st.success(
    f"Best model by accuracy in this evaluation: {best_model}"
)


# Confusion matrices
st.subheader("📉 Confusion Matrices")

st.caption(
    "Rows represent actual classes; columns represent predicted classes."
)

columns = st.columns(len(results))

for index, (name, result) in enumerate(results.items()):

    with columns[index]:

        st.markdown(f"**{name}**")

        figure, axis = plt.subplots(figsize=(4, 3))

        sns.heatmap(
            result["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
            ax=axis
        )

        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name)

        st.pyplot(figure)
        plt.close(figure)


st.divider()

st.caption(
    "ML Model Evaluation Lab | Built with Python, Scikit-learn and Streamlit"
)
