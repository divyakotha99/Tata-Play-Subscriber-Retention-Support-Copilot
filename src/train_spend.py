
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA = PROJECT_ROOT / "data" / "clean"
OUTPUTS = PROJECT_ROOT / "outputs"

# --------------------------------------------------
# 1. LOAD CLEANED SUBSCRIBER DATA
# --------------------------------------------------

df = pd.read_csv(CLEAN_DATA / "subscribers_clean.csv")

print("Subscriber dataset loaded successfully!")
print("Total subscribers:", len(df))

# Select subscribers who have not churned
active_df = df[df["churned"] == 0].copy()

print("\nNon-churned subscribers:", len(active_df))

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = active_df[features]
y = active_df[target]

# --------------------------------------------------
# 2. CORRELATION ANALYSIS
# --------------------------------------------------

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = active_df[correlation_features].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

print("\nFEATURE PAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                correlation_features[i],
                "and",
                correlation_features[j],
                ":",
                round(correlation, 3)
            )

# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nSPEND MODEL DATA SPLIT")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 4. LINEAR REGRESSION
# --------------------------------------------------

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("\nLINEAR REGRESSION RESULTS")
print("R2 Score:", round(r2_score(y_test, linear_predictions), 4))
print("MAE:", round(mean_absolute_error(y_test, linear_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, linear_predictions)), 2))

# --------------------------------------------------
# 5. RIDGE REGRESSION WITH GRID SEARCH
# --------------------------------------------------

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_params = {
    "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
}

ridge_grid = GridSearchCV(
    ridge_pipeline,
    ridge_params,
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

ridge_predictions = ridge_grid.predict(X_test)

print("\nRIDGE REGRESSION RESULTS")
print("Best Alpha:", ridge_grid.best_params_["model__alpha"])
print("Best CV R2:", round(ridge_grid.best_score_, 4))
print("Test R2:", round(r2_score(y_test, ridge_predictions), 4))
print("MAE:", round(mean_absolute_error(y_test, ridge_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, ridge_predictions)), 2))

# --------------------------------------------------
# 6. LASSO REGRESSION WITH GRID SEARCH
# --------------------------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_params = {
    "model__alpha": [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
}

lasso_grid = GridSearchCV(
    lasso_pipeline,
    lasso_params,
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

lasso_predictions = lasso_grid.predict(X_test)

print("\nLASSO REGRESSION RESULTS")
print("Best Alpha:", lasso_grid.best_params_["model__alpha"])
print("Best CV R2:", round(lasso_grid.best_score_, 4))
print("Test R2:", round(r2_score(y_test, lasso_predictions), 4))
print("MAE:", round(mean_absolute_error(y_test, lasso_predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, lasso_predictions)), 2))

# --------------------------------------------------
# 7. LASSO FEATURE COEFFICIENTS
# --------------------------------------------------

lasso_coefficients = lasso_grid.best_estimator_.named_steps["model"].coef_

coefficient_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": lasso_coefficients
})

print("\nLASSO FEATURE COEFFICIENTS")
print(coefficient_df.to_string(index=False))

# --------------------------------------------------
# 8. COEFFICIENT STABILITY
# --------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

hours_index = features.index("hours_watched_per_week")

for k in range(5):

    sampled_X = X_train.sample(frac=0.8, random_state=k)
    sampled_y = y_train.loc[sampled_X.index]

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr.fit(sampled_X, sampled_y)

    linear_coefficients.append(
        lr.named_steps["model"].coef_[hours_index]
    )

    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge.fit(sampled_X, sampled_y)

    ridge_coefficients.append(
        ridge.named_steps["model"].coef_[hours_index]
    )

print("\nCOEFFICIENT STABILITY")
print("Linear Regression Std:", round(np.std(linear_coefficients), 4))
print("Ridge Regression Std:", round(np.std(ridge_coefficients), 4))

# --------------------------------------------------
# 9. LOAD CHURN MODEL
# --------------------------------------------------

churn_model_path = OUTPUTS / "churn_model.joblib"
churn_model = joblib.load(churn_model_path)

print("\nChurn model loaded successfully!")

# --------------------------------------------------
# 10. LOAD TEST SUBSCRIBER DATA
# --------------------------------------------------

test_scores = pd.read_csv(OUTPUTS / "test_scores.csv")

print("\nTEST SUBSCRIBER DATA LOADED")
print("Total test subscribers:", len(test_scores))

# Restore subscriber IDs if they are missing.
# The saved test rows follow the original X_test order.
# Recover subscriber IDs using the original churn test split
churn_test_ids = pd.read_csv(
    OUTPUTS / "test_scores.csv"
)

# Recreate the original churn test split
churn_X = df.drop(
    columns=[
        "subscriber_id",
        "churned",
        "next_cycle_recharge_inr"
    ]
)

churn_y = df["churned"]

_, churn_X_test, _, _ = train_test_split(
    churn_X,
    churn_y,
    test_size=0.20,
    random_state=42,
    stratify=churn_y
)

# Match the 480 test rows with their original subscriber IDs
test_scores["subscriber_id"] = df.loc[
    churn_X_test.index, "subscriber_id"
].values

# --------------------------------------------------
# 11. PREDICT NEXT-CYCLE RECHARGE
# --------------------------------------------------

test_scores["predicted_next_recharge_inr"] = (
    ridge_grid.best_estimator_.predict(test_scores[features])
)

print("\nNEXT RECHARGE PREDICTIONS")
print(test_scores[
    ["churn_probability", "predicted_next_recharge_inr"]
].head())

# --------------------------------------------------
# 12. CALCULATE REVENUE AT RISK
# --------------------------------------------------

test_scores["revenue_at_risk_inr"] = (
    test_scores["churn_probability"]
    * test_scores["predicted_next_recharge_inr"]
)

print("\nREVENUE AT RISK CALCULATED")
print(test_scores[
    [
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr"
    ]
].head())

# --------------------------------------------------
# 13. MERGE CUSTOMER SEGMENTS
# --------------------------------------------------

segments = pd.read_csv(OUTPUTS / "segments.csv")

test_scores = test_scores.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

print("\nCUSTOMER SEGMENTS MERGED")
print(test_scores[
    ["subscriber_id", "segment_name"]
].head())

# --------------------------------------------------
# 14. SELECT TOP 15 RETENTION PRIORITIES
# --------------------------------------------------

retention_priority = test_scores.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15).copy()

priority_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "actual_churn"
]

retention_priority = retention_priority[priority_columns]

# Rename actual_churn to churned
retention_priority = retention_priority.rename(
    columns={"actual_churn": "churned"}
)

# Save output
retention_priority.to_csv(
    OUTPUTS / "retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(retention_priority.to_string(index=False))

print("\nTOTAL REVENUE AT RISK (TOP 15):")
print(round(retention_priority["revenue_at_risk_inr"].sum(), 2))

print(
    "\nACTUALLY CHURNED SUBSCRIBERS IN TOP 15:",
    int(retention_priority["churned"].sum())
)

print("\nRetention priority file saved successfully!")
