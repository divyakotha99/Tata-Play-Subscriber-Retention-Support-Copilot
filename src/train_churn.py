
import pandas as pd
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Clean data folder
CLEAN_DATA = PROJECT_ROOT / "data" / "clean"

# Load cleaned subscriber data
df = pd.read_csv(CLEAN_DATA / "subscribers_clean.csv")

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nFirst 5 records:")
print(df.head().to_string())

print("\nChurn distribution:")
print(df["churned"].value_counts())

# Separate target variable
y = df["churned"]

# Remove columns that should not be used for prediction
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "next_cycle_recharge_inr"
])

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget variable shape:", y.shape)
print("Feature dataset shape:", X.shape)

from sklearn.model_selection import train_test_split

# First split: 80% training + validation, 20% testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 60% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split completed!")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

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

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("\nPreprocessing pipeline created successfully!")

# Fit preprocessing on training data and transform it
X_train_processed = preprocessor.fit_transform(X_train)

print("\nPreprocessing completed successfully!")
print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Define three machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42
    )
}

print("\nThree machine learning models created:")
for name in models:
    print(name)

# Train and evaluate all three models
results = []

for name, model in models.items():

    # Combine preprocessing and model
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Predict validation results
    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    # Calculate performance metrics
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred),
        "Recall": recall_score(y_val, y_pred),
        "F1 Score": f1_score(y_val, y_pred),
        "ROC-AUC": roc_auc_score(y_val, y_prob)
    })

# Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df.round(4).to_string(index=False))

# Save model comparison results
output_path = PROJECT_ROOT / "outputs" / "model_comparison.csv"

results_df.to_csv(output_path, index=False)

print("\nModel comparison saved successfully!")
print("Saved at:", output_path)

# Select the best model
best_model_name = "Logistic Regression"

print("\nSelected best model:", best_model_name)

# Combine training and validation datasets
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

print("\nFinal training records:", len(X_train_final))
print("Testing records:", len(X_test))

# Create and train the final Logistic Regression model
final_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

final_model.fit(X_train_final, y_train_final)

print("\nFinal Logistic Regression model trained successfully!")

# Evaluate final model on test data
y_test_pred = final_model.predict(X_test)
y_test_prob = final_model.predict_proba(X_test)[:, 1]

print("\nFINAL TEST PERFORMANCE")
print("Accuracy:", round(accuracy_score(y_test, y_test_pred), 4))
print("Precision:", round(precision_score(y_test, y_test_pred), 4))
print("Recall:", round(recall_score(y_test, y_test_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_test_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_test_prob), 4))

# Save the final trained model
import joblib

model_path = PROJECT_ROOT / "outputs" / "churn_model.joblib"

joblib.dump(final_model, model_path)

print("\nFinal model saved successfully!")
print("Saved at:", model_path)

# Create test prediction results
test_scores = X_test.copy()

# Restore subscriber IDs using original DataFrame indexes
test_scores["subscriber_id"] = df.loc[
    X_test.index, "subscriber_id"
].values

test_scores["actual_churn"] = y_test.values
test_scores["churn_probability"] = y_test_prob
test_scores["predicted_churn"] = y_test_pred

# Save test scores only once
scores_path = PROJECT_ROOT / "outputs" / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

print("\nTest scores saved successfully!")
print("Total test subscribers:", len(test_scores))
print("Unique subscriber IDs:", test_scores["subscriber_id"].nunique())
print("Saved at:", scores_path)
