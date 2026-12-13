"""Model training: tune XGBoost, log every trial to MLflow, evaluate, and save the best model."""
import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "tourism_project/deployment/best_model.joblib"

# Use the MLflow server if the workflow provides its address, otherwise a local database file
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("tourism-package-prediction")

# 1. Load the splits produced by the data preparation step
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
ytest = pd.read_csv("ytest.csv").squeeze("columns")

# 2. Preprocessing: scale numbers, one-hot encode text columns
categorical = Xtrain.select_dtypes(exclude="number").columns.tolist()
numeric = Xtrain.select_dtypes(include="number").columns.tolist()
preprocessor = make_column_transformer(
    (StandardScaler(), numeric),
    (OneHotEncoder(handle_unknown="ignore"), categorical),
)

# 3. Model and parameter grid
weight = (ytrain == 0).sum() / (ytrain == 1).sum()      # non-buyers per buyer
model = xgb.XGBClassifier(scale_pos_weight=weight, eval_metric="logloss", random_state=42, n_jobs=1)
pipeline = make_pipeline(preprocessor, model)
param_grid = {
    "xgbclassifier__n_estimators": [200, 400],
    "xgbclassifier__max_depth": [4, 6],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.7, 1.0],
}
search = GridSearchCV(pipeline, param_grid, scoring="f1",
                      cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1)

with mlflow.start_run(run_name="xgboost-grid-search"):
    search.fit(Xtrain, ytrain)

    # 4. Log every tried parameter combination as its own nested run
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"trial-{i + 1}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_f1_mean", results["mean_test_score"][i])
            mlflow.log_metric("cv_f1_std", results["std_test_score"][i])

    # 5. Evaluate the best model on train and test data
    best = search.best_estimator_
    mlflow.log_params(search.best_params_)
    mlflow.log_param("scale_pos_weight", round(weight, 3))
    mlflow.log_metric("best_cv_f1", search.best_score_)

    for name, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred = best.predict(X)
        proba = best.predict_proba(X)[:, 1]
        scores = {
            f"{name}_accuracy": accuracy_score(y, pred),
            f"{name}_precision": precision_score(y, pred),
            f"{name}_recall": recall_score(y, pred),
            f"{name}_f1": f1_score(y, pred),
            f"{name}_roc_auc": roc_auc_score(y, proba),
        }
        mlflow.log_metrics(scores)
        print(f"\n===== {name.upper()} =====")
        print(classification_report(y, pred, digits=3))
        print(f"ROC AUC: {scores[name + '_roc_auc']:.3f}")

    # 6. Save the best model where the Streamlit app expects it
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    mlflow.log_artifact(MODEL_PATH)

print("\nBest parameters:", search.best_params_)
print(f"Best cross-validation F1: {search.best_score_:.3f}")
print("Model saved to", MODEL_PATH)
