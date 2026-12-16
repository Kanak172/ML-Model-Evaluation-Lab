# 📊 Model Evaluation Results

## 1. Model Performance

Both models were trained and evaluated using the Telco Customer Churn dataset.

The models were evaluated using four classification metrics:

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 |
| Random Forest | 0.7779 | 0.6034 | 0.4759 | 0.5321 |

## 2. Evaluation Methodology

The following configuration was used for model evaluation:

- **Dataset:** Telco Customer Churn
- **Total Records:** 7,043
- **Train-Test Split:** 80-20
- **Random State:** 42
- **Stratification:** Enabled using `stratify=y`
- **Evaluation Metrics:** Accuracy, Precision, Recall, and F1-Score

## 3. Data Preprocessing

The following preprocessing operations were applied:

- Removed the `customerID` column.
- Converted `TotalCharges` into numeric format.
- Used median imputation for missing numerical values.
- Used most-frequent imputation for missing categorical values.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Used Scikit-learn Pipelines and `ColumnTransformer` to organize preprocessing and prevent data leakage.

## 4. Confusion Matrices

The confusion matrices show how accurately each model classified customers into the two target categories.

### Logistic Regression

```text
[[926 109]
 [165 209]]
```

### Random Forest

```text
[[918 117]
 [196 178]]
```

## 5. Model Comparison

Logistic Regression achieved better performance than Random Forest across all four evaluation metrics in this experiment.

Its performance included:

- **Accuracy:** 80.55%
- **Precision:** 65.72%
- **Recall:** 55.88%
- **F1-Score:** 60.40%

Random Forest achieved an accuracy of 77.79% and an F1-score of 53.21%.

Based on these results, Logistic Regression performed better on this dataset and evaluation setup.

However, the recall scores indicate that identifying customers who actually churn remains an area for improvement.

## 6. Conclusion

This experiment demonstrates an end-to-end machine learning classification workflow, from data preprocessing and model training to performance evaluation and visualization.

The comparison highlights that a simpler model, Logistic Regression, can outperform a more complex model, Random Forest, depending on the dataset and evaluation setup.