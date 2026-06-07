# =========================================================
# MERCEDES-BENZ GREENER MANUFACTURING
# COMPLETE KAGGLE-READY PIPELINE
#
# Safe OHE -> zero-variance filtering -> fold-level feature selection
# -> Averaged XGBoost -> submission.csv -> Tableau output files
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from xgboost import XGBRegressor

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.feature_selection import VarianceThreshold


# =========================================================
# 0. SETTINGS
# =========================================================

DATA_PATH = Path(__file__).resolve().parent

TRAIN_FILE = DATA_PATH / "train.csv"
TEST_FILE = DATA_PATH / "test.csv"
SAMPLE_SUBMISSION_FILE = DATA_PATH / "sample_submission.csv"

TARGET_COL = "y"
ID_COL = "ID"

N_SPLITS = 5
TOP_K = 300
RANDOM_STATE = 42


# =========================================================
# 1. LOAD DATA
# =========================================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

# Use sample_submission.csv if it exists.
# If not, create the submission format directly from test.csv.
if SAMPLE_SUBMISSION_FILE.exists():
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_FILE)
else:
    sample_submission = pd.DataFrame({
        ID_COL: test_df[ID_COL],
        TARGET_COL: 0
    })

print("==============================")
print("DATA LOADED")
print("==============================")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("Sample submission shape:", sample_submission.shape)

print("\nTrain preview:")
print(train_df.head())

print("\nTest preview:")
print(test_df.head())

print("\nSample submission preview:")
print(sample_submission.head())

# =========================================================
# 2. BASIC DATA VALIDATION / EDA
# =========================================================

print("\n==============================")
print("BASIC DATA CHECKS")
print("==============================")
print("Missing values in train:", train_df.isnull().sum().sum())
print("Missing values in test:", test_df.isnull().sum().sum())
print("Duplicate rows in train:", train_df.duplicated().sum())

print("\nTarget variable summary:")
print(train_df[TARGET_COL].describe())

print("\nTarget percentiles:")
print(train_df[TARGET_COL].quantile([0.50, 0.75, 0.90, 0.95, 0.99, 0.999]))


# =========================================================
# 3. SEPARATE TARGET, IDS, AND FEATURES
# =========================================================

train_ids = train_df[ID_COL].reset_index(drop=True)
test_ids = test_df[ID_COL].reset_index(drop=True)

y = train_df[TARGET_COL].reset_index(drop=True)

# ID is removed from modelling because it is an identifier, not a true predictor.
train_features = train_df.drop(columns=[TARGET_COL, ID_COL])
test_features = test_df.drop(columns=[ID_COL])


# =========================================================
# 4. SAFE ONE-HOT ENCODING
# =========================================================
# The categorical variables are nominal. One-hot encoding avoids creating
# false ordinal relationships that would occur with LabelEncoder.
# Train and test are encoded together so that both sets have identical columns.

combined = pd.concat([train_features, test_features], axis=0, ignore_index=True)
combined_encoded = pd.get_dummies(combined, drop_first=False)

X_full = combined_encoded.iloc[:len(train_df)].reset_index(drop=True)
X_test_full = combined_encoded.iloc[len(train_df):].reset_index(drop=True)

print("\n==============================")
print("ONE-HOT ENCODING COMPLETE")
print("==============================")
print("Encoded train shape:", X_full.shape)
print("Encoded test shape:", X_test_full.shape)


# =========================================================
# 5. ZERO-VARIANCE FEATURE FILTERING
# =========================================================
# Features with only one value cannot help the model discriminate between
# different vehicle configurations.

vt = VarianceThreshold(threshold=0.0)

X_full_vt = pd.DataFrame(
    vt.fit_transform(X_full),
    columns=X_full.columns[vt.get_support()]
)

X_test_full_vt = pd.DataFrame(
    vt.transform(X_test_full),
    columns=X_full.columns[vt.get_support()]
)

print("\n==============================")
print("ZERO-VARIANCE FILTERING COMPLETE")
print("==============================")
print("Train shape after filtering:", X_full_vt.shape)
print("Test shape after filtering:", X_test_full_vt.shape)
print("Removed features:", X_full.shape[1] - X_full_vt.shape[1])


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def regression_metrics(y_true, y_pred):
    """Return common regression evaluation metrics."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    return {
        "R2": r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse
    }


def assign_scheduling_band(prediction):
    """Convert predicted test duration into operational scheduling bands."""
    if prediction < 90:
        return "Standard priority"
    elif prediction <= 120:
        return "Standard with increased monitoring"
    else:
        return "Capacity planning / engineering review"


# =========================================================
# 7. CROSS-VALIDATED AVERAGED XGBOOST
# =========================================================
# Feature selection is performed inside each fold. This avoids using validation
# information during feature selection and produces a cleaner estimate of model
# generalisation.

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

actual_top_k = min(TOP_K, X_full_vt.shape[1])

oof_preds = np.zeros(len(X_full_vt))
test_preds = np.zeros(len(X_test_full_vt))

cv_summary = []
feature_importance_frames = []

print("\n==============================")
print("RUNNING AVERAGED XGBOOST CV")
print("==============================")

for fold, (train_idx, val_idx) in enumerate(kf.split(X_full_vt), 1):
    print(f"\nFold {fold}/{N_SPLITS}")

    X_tr = X_full_vt.iloc[train_idx]
    X_val = X_full_vt.iloc[val_idx]

    y_tr = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # -----------------------------------------------------
    # 7.1 Fold-level feature selection model
    # -----------------------------------------------------

    selector = XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    selector.fit(X_tr, y_tr)

    selector_importance = pd.DataFrame({
        "feature": X_tr.columns,
        "importance": selector.feature_importances_
    }).sort_values("importance", ascending=False)

    top_features = selector_importance.head(actual_top_k)["feature"].tolist()

    X_tr_sel = X_tr[top_features]
    X_val_sel = X_val[top_features]
    X_test_sel = X_test_full_vt[top_features]

    # -----------------------------------------------------
    # 7.2 XGBoost model 1
    # -----------------------------------------------------

    xgb_model_1 = XGBRegressor(
        n_estimators=5000,
        learning_rate=0.01,
        max_depth=3,
        min_child_weight=8,
        subsample=0.70,
        colsample_bytree=0.70,
        reg_alpha=0.20,
        reg_lambda=5.00,
        gamma=0.00,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        early_stopping_rounds=100
    )

    xgb_model_1.fit(
        X_tr_sel,
        y_tr,
        eval_set=[(X_val_sel, y_val)],
        verbose=False
    )

    # -----------------------------------------------------
    # 7.3 XGBoost model 2
    # -----------------------------------------------------
    # The second model uses slightly different depth and regularisation.
    # Averaging both models helps reduce prediction variance.

    xgb_model_2 = XGBRegressor(
        n_estimators=5000,
        learning_rate=0.015,
        max_depth=2,
        min_child_weight=10,
        subsample=0.65,
        colsample_bytree=0.65,
        reg_alpha=0.50,
        reg_lambda=8.00,
        gamma=0.10,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=2026,
        n_jobs=-1,
        early_stopping_rounds=100
    )

    xgb_model_2.fit(
        X_tr_sel,
        y_tr,
        eval_set=[(X_val_sel, y_val)],
        verbose=False
    )

    # -----------------------------------------------------
    # 7.4 Average validation and test predictions
    # -----------------------------------------------------

    val_preds_1 = xgb_model_1.predict(X_val_sel)
    val_preds_2 = xgb_model_2.predict(X_val_sel)
    val_preds_avg = 0.5 * val_preds_1 + 0.5 * val_preds_2

    oof_preds[val_idx] = val_preds_avg

    test_preds_1 = xgb_model_1.predict(X_test_sel)
    test_preds_2 = xgb_model_2.predict(X_test_sel)
    test_preds += (0.5 * test_preds_1 + 0.5 * test_preds_2) / N_SPLITS

    fold_metrics = regression_metrics(y_val, val_preds_avg)

    cv_summary.append({
        "fold": fold,
        "R2": fold_metrics["R2"],
        "MAE": fold_metrics["MAE"],
        "MSE": fold_metrics["MSE"],
        "RMSE": fold_metrics["RMSE"],
        "model_1_best_iteration": getattr(xgb_model_1, "best_iteration", None),
        "model_2_best_iteration": getattr(xgb_model_2, "best_iteration", None)
    })

    print("Fold R2:", round(fold_metrics["R2"], 5))
    print("Fold MAE:", round(fold_metrics["MAE"], 5))
    print("Fold RMSE:", round(fold_metrics["RMSE"], 5))

    fold_importance = pd.DataFrame({
        "feature": top_features,
        "importance_model_1": xgb_model_1.feature_importances_,
        "importance_model_2": xgb_model_2.feature_importances_
    })

    fold_importance["average_importance"] = (
        fold_importance["importance_model_1"] + fold_importance["importance_model_2"]
    ) / 2

    fold_importance["fold"] = fold
    feature_importance_frames.append(fold_importance)


# =========================================================
# 8. FINAL CV SUMMARY
# =========================================================

cv_summary_df = pd.DataFrame(cv_summary)
overall_metrics = regression_metrics(y, oof_preds)

print("\n==============================")
print("AVERAGED XGBOOST CV SUMMARY")
print("==============================")
print(cv_summary_df[["fold", "R2", "MAE", "RMSE"]])

print("\nMean Fold R2:", round(cv_summary_df["R2"].mean(), 5))
print("Std Fold R2:", round(cv_summary_df["R2"].std(), 5))
print("OOF R2:", round(overall_metrics["R2"], 5))
print("OOF MAE:", round(overall_metrics["MAE"], 5))
print("OOF RMSE:", round(overall_metrics["RMSE"], 5))

cv_summary_df.to_csv("cv_summary_averaged_xgboost.csv", index=False)


# =========================================================
# 9. FEATURE IMPORTANCE OUTPUT FOR REPORT AND TABLEAU
# =========================================================

all_importances = pd.concat(feature_importance_frames, axis=0)

final_importance = (
    all_importances
    .groupby("feature", as_index=False)["average_importance"]
    .mean()
    .sort_values("average_importance", ascending=False)
)

final_importance.to_csv("feature_importance.csv", index=False)

print("\n==============================")
print("TOP 10 FEATURES")
print("==============================")
print(final_importance.head(10).to_string(index=False))


# =========================================================
# 10. TABLEAU TRAINING OUTPUT
# =========================================================
# This output supports the Tableau dashboard by showing actual duration,
# predicted duration, residuals, errors, and scheduling bands.

tableau_train_output = pd.DataFrame({
    "ID": train_ids,
    "Actual_Test_Duration": y,
    "Predicted_Test_Duration": oof_preds
})

tableau_train_output["Residual"] = (
    tableau_train_output["Actual_Test_Duration"] -
    tableau_train_output["Predicted_Test_Duration"]
)

tableau_train_output["Absolute_Error"] = tableau_train_output["Residual"].abs()

tableau_train_output["Actual_Scheduling_Band"] = (
    tableau_train_output["Actual_Test_Duration"].apply(assign_scheduling_band)
)

tableau_train_output["Predicted_Scheduling_Band"] = (
    tableau_train_output["Predicted_Test_Duration"].apply(assign_scheduling_band)
)

tableau_train_output.to_csv("tableau_training_predictions.csv", index=False)

print("\nCreated: tableau_training_predictions.csv")


# =========================================================
# 11. TABLEAU TEST OUTPUT
# =========================================================

tableau_test_output = pd.DataFrame({
    "ID": test_ids,
    "Predicted_Test_Duration": test_preds
})

tableau_test_output["Predicted_Scheduling_Band"] = (
    tableau_test_output["Predicted_Test_Duration"].apply(assign_scheduling_band)
)

tableau_test_output.to_csv("tableau_test_predictions.csv", index=False)

print("Created: tableau_test_predictions.csv")


# =========================================================
# 12. KAGGLE SUBMISSION FILE
# =========================================================
# The sample submission is used to preserve Kaggle's required file structure.

submission = sample_submission.copy()
submission[TARGET_COL] = test_preds

submission.to_csv(DATA_PATH / "submission.csv", index=False)

print("\nsubmission.csv created successfully.")
print(submission.head())


# =========================================================
# 13. OPTIONAL: SAVE OUT-OF-FOLD PREDICTIONS ONLY
# =========================================================

oof_output = pd.DataFrame({
    "ID": train_ids,
    "Actual_y": y,
    "OOF_Predicted_y": oof_preds
})

oof_output.to_csv("oof_predictions.csv", index=False)

print("Created: oof_predictions.csv")

print("\n==============================")
print("PIPELINE COMPLETE")
print("==============================")
