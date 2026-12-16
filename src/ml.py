"""
Machine learning workflow for the Customer Churn Prediction project.

This module:
- Loads the original training and test splits from the Stage 1 SQLite database
  through the existing Stage 3 DataProcessor class.
- Uses Stage 2 cleaning helpers without removing missing predictor values.
- Creates four deterministic, row-level engineered features.
- Builds preprocessing and classification pipelines.
- Evaluates models (including a baseline) using stratified cross-validation.
- Selects a model and a decision threshold using training data only.
- Fits models on the full original training set.
- Evaluates fitted models on the untouched original test set.
- Predicts churn for new, unlabelled customers.

Before trusting any score, confirm that every feature (for example
Last_Interaction and Total_Spend) is known before the customer churns,
and measured the same way at prediction time.

Run this module from a notebook by importing its functions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import processing as pr
from .data_processor import DataProcessor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = pr.DB_PATH

TARGET_COLUMN = pr.TARGET_COLUMN
SOURCE_COLUMN = "source_split"

EXCLUDED_COLUMNS = [
    "record_id",
    "CustomerID",
    SOURCE_COLUMN,
    TARGET_COLUMN,
]

NUMERICAL_FEATURES = [
    "Age",
    "Tenure",
    "Usage_Frequency",
    "Support_Calls",
    "Payment_Delay",
    "Total_Spend",
    "Last_Interaction",
    "spend_per_month",
    "calls_per_month",
    "contract_months",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Subscription_Type",
    "Contract_Length",
    "age_group",
]

RAW_FEATURE_COLUMNS = pr.FEATURE_COLUMNS.copy()
ENGINEERED_NUMERICAL_FEATURES = [
    "spend_per_month",
    "calls_per_month",
    "contract_months",
]
ENGINEERED_CATEGORICAL_FEATURES = ["age_group"]

# Broader ML bins keep valid ages outside Stage 2's 18-65 charting range
# from becoming missing solely because of the age-group boundaries.
ML_AGE_BINS = [0, 30, 40, 50, np.inf]
ML_AGE_LABELS = ["30 and under", "31-40", "41-50", "51+"]

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

BASELINE_NAME = "Baseline"

# zero_division=0 avoids warnings when a model (such as the baseline)
# never predicts the positive class.
SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}


def _clean_target(df, split_name):
    """Drop rows without a target and require the rest to be exactly 0 or 1."""
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    if df.empty:
        raise ValueError(
            f"No records with a known target remain in {split_name}."
        )

    # Validate BEFORE casting: astype(int) would turn 0.7 into 0.
    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if not target.isin([0, 1]).all():
        raise ValueError(f"{split_name} target must contain only 0 and 1.")

    df[TARGET_COLUMN] = target.astype(int)
    assert df[TARGET_COLUMN].isin([0, 1]).all(), "Target cleaning failed."
    return df


def _check_threshold(threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

def _coerce_predictors(df):
    """Apply identical type cleaning at training and prediction time."""
    out = df.copy()

    for column in pr.NUMERIC_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    for column in pr.CATEGORICAL_COLUMNS:
        out[column] = out[column].astype("object")
        out[column] = out[column].where(out[column].notna(), np.nan)

    return out


def _prepare_split(raw_df, split_name):
    """Clean one split while preserving missing predictor values for imputation."""
    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if raw_df.empty:
        raise ValueError(f"The {split_name} dataset is empty.")

    required = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    pr.check_columns(raw_df, required)

    # Reuse Stage 2 cleaning helpers, but deliberately do NOT call
    # pr.clean_data(): fix_dtypes() and its final assertion reject missing
    # predictors before the sklearn imputers can handle them.
    clean = pr.drop_empty_rows(raw_df)
    clean = pr.drop_rows_without_target(clean)
    clean = pr.remove_duplicates(clean)
    if clean.empty:
        raise ValueError(f"No labelled records remain in {split_name}.")

    target = pd.to_numeric(clean[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError(f"{split_name} target must contain only 0 and 1.")
    clean[TARGET_COLUMN] = target.astype(int)

    # Coerce malformed values to NaN; imputation statistics are learned
    # later inside each training-fold pipeline.
    return _coerce_predictors(clean)


def add_ml_features(df):
    """Create deterministic row-level features without fitting on a dataset."""
    pr.check_columns(df, RAW_FEATURE_COLUMNS)
    out = df.copy()

    tenure = pd.to_numeric(out["Tenure"], errors="coerce")
    valid_tenure = tenure.where(tenure > 0)
    spend = pd.to_numeric(out["Total_Spend"], errors="coerce")
    calls = pd.to_numeric(out["Support_Calls"], errors="coerce")

    out["spend_per_month"] = (spend / valid_tenure).round(2)
    out["calls_per_month"] = (calls / valid_tenure).round(3)

    contract_months = out["Contract_Length"].map(pr.CONTRACT_MONTHS)
    unknown = (
        set(out["Contract_Length"].dropna().unique())
        - set(pr.CONTRACT_MONTHS)
    )
    if unknown:
        raise ValueError(f"Unknown contract types: {sorted(unknown)}")
    out["contract_months"] = pd.to_numeric(
        contract_months, errors="coerce"
    )

    age = pd.to_numeric(out["Age"], errors="coerce")
    out["age_group"] = pd.cut(
        age, bins=ML_AGE_BINS, labels=ML_AGE_LABELS
    ).astype("object")
    out["age_group"] = out["age_group"].where(
        pd.notna(out["age_group"]), np.nan
    )
    return out


def load_customer_data(db_path=DB_PATH, processor=None):
    """Load and prepare the original train/test splits from SQLite."""
    processor = processor or DataProcessor(db_path=db_path)
    train_raw = processor.load(split="train")
    test_raw = processor.load(split="test")

    train_df = _prepare_split(train_raw, "Training")
    test_df = _prepare_split(test_raw, "Test")

    # Apply only deterministic, per-row transformations separately.
    train_df = add_ml_features(train_df)
    test_df = add_ml_features(test_df)

    if train_df.empty or test_df.empty:
        raise ValueError("Both original train and test splits must be non-empty.")
    return train_df, test_df


def prepare_features(train_df, test_df):
    """Separate predictors and target without using identifier columns."""
    X_train = train_df.drop(columns=EXCLUDED_COLUMNS)
    y_train = train_df[TARGET_COLUMN].copy()

    X_test = test_df.drop(columns=EXCLUDED_COLUMNS)
    y_test = test_df[TARGET_COLUMN].copy()

    for name, features in (("Training", X_train), ("Test", X_test)):
        if features.empty:
            raise ValueError(f"{name} features are empty.")
        if set(features.columns) != set(FEATURE_COLUMNS):
            raise ValueError(
                f"{name} feature columns do not match the expected list."
            )

    # Keep the same column order in both datasets.
    X_train = X_train[FEATURE_COLUMNS]
    X_test = X_test[FEATURE_COLUMNS]

    assert list(X_train.columns) == list(X_test.columns), "Columns differ."
    assert not set(EXCLUDED_COLUMNS) & set(X_train.columns), "ID/target leak."
    assert X_train.index.equals(y_train.index), "Training rows misaligned."
    assert X_test.index.equals(y_test.index), "Test rows misaligned."

    return X_train, X_test, y_train, y_test


def compare_splits(train_df, test_df):
    """Compare churn rate, numeric means and category shares across splits.

    Large differences suggest that cross-validation scores will not carry
    over to the test set. Use this as a diagnostic, not to tune the model.
    """
    rows = {}
    for split_name, df in (("train", train_df), ("test", test_df)):
        values = {"churn_rate": df[TARGET_COLUMN].mean()}
        for column in NUMERICAL_FEATURES:
            values[f"{column} (mean)"] = df[column].mean()
        for column in CATEGORICAL_FEATURES:
            shares = df[column].value_counts(normalize=True)
            for category, share in shares.items():
                values[f"{column}={category} (share)"] = share
        rows[split_name] = pd.Series(values)

    comparison = pd.DataFrame(rows)

    # A category absent from one split has a true share of 0. Missing
    # means and churn rates stay NaN.
    is_share = comparison.index.str.endswith("(share)")
    comparison.loc[is_share] = comparison.loc[is_share].fillna(0)
    return comparison


def build_preprocessor():
    """Create separate preprocessing steps for numerical and categorical data."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_models():
    """Build the baseline, Logistic Regression and Random Forest pipelines."""
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(max_iter=1000),
            ),
        ]
    )

    random_forest_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="prior")),
        ]
    )

    return {
        BASELINE_NAME: baseline_pipeline,
        "Logistic Regression": logistic_pipeline,
        "Random Forest": random_forest_pipeline,
    }


def _check_cv_inputs(X_train, y_train, n_splits):
    """Validate training data before any stratified cross-validation."""
    if X_train.empty or y_train.empty:
        raise ValueError("Training features or target are empty.")
    if len(X_train) != len(y_train):
        raise ValueError("Training features and target have different lengths.")
    if not X_train.index.equals(y_train.index):
        raise ValueError("Training feature and target indices do not match.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    class_counts = y_train.value_counts()
    if len(class_counts) != 2 or class_counts.min() < n_splits:
        raise ValueError(
            "Both target classes need at least n_splits observations."
        )


def run_cross_validation(
    models,
    X_train,
    y_train,
    n_splits=5,
    random_state=42,
):
    """Evaluate each pipeline with the same stratified folds."""
    if not models:
        raise ValueError("No models were provided for cross-validation.")
    _check_cv_inputs(X_train, y_train, n_splits)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    results = []

    for model_name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING_METRICS,
            n_jobs=1,
            error_score="raise",
        )

        row = {"Model": model_name}
        for metric in SCORING_METRICS:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()

        results.append(row)

    return pd.DataFrame(results).set_index("Model")


def fit_models(models, X_train, y_train):
    """Fit each model pipeline on the complete original training dataset."""
    if not models:
        raise ValueError("No models were provided for fitting.")
    if X_train.empty or y_train.empty:
        raise ValueError("Training features or target are empty.")
    if len(X_train) != len(y_train):
        raise ValueError("Training features and target have different lengths.")

    fitted_models = {}

    for model_name, model in models.items():
        try:
            model.fit(X_train, y_train)
        except (ValueError, TypeError, MemoryError) as error:
            raise RuntimeError(
                f"Model training failed for '{model_name}': {error}"
            ) from error
        fitted_models[model_name] = model

    assert fitted_models.keys() == models.keys(), "A model was not fitted."
    return fitted_models


def select_best_model(cv_results, metric="roc_auc"):
    """Return the name of the best non-baseline model by mean CV score."""
    column = f"{metric}_mean"
    if column not in cv_results.columns:
        raise ValueError(f"Unknown metric: {metric}")

    candidates = cv_results.drop(index=BASELINE_NAME, errors="ignore")
    if candidates.empty:
        raise ValueError("There are no candidate models to select from.")

    return candidates[column].idxmax()


def tune_threshold(model, X_train, y_train, n_splits=5, random_state=42):
    """Find the threshold with the best F1 on out-of-fold training data."""
    _check_cv_inputs(X_train, y_train, n_splits)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    probabilities = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]

    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [
        f1_score(y_train, probabilities > threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Calculate test metrics and detailed classification outputs."""
    if X_test.empty or y_test.empty:
        raise ValueError("Test features or target are empty.")
    if len(X_test) != len(y_test):
        raise ValueError("Test features and target have different lengths.")

    if not X_test.index.equals(y_test.index):
        raise ValueError("Test feature and target indices do not match.")
    _check_threshold(threshold)

    probabilities = model.predict_proba(X_test)[:, 1]
    # Strictly greater than: at 0.5 this matches model.predict().
    predictions = (probabilities > threshold).astype(int)

    return {
        "metrics": {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_test, probabilities),
        },
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0,
            output_dict=True,
        ),
    }


def evaluate_models(fitted_models, X_test, y_test, thresholds=None):
    """Evaluate all fitted models and return metrics plus detailed results.

    thresholds maps model names to decision thresholds tuned on training
    data. Models not listed use 0.5.
    """
    thresholds = thresholds or {}
    unknown = set(thresholds) - set(fitted_models)
    if unknown:
        raise ValueError(f"Thresholds given for unknown models: {unknown}")
    summary_rows = []
    detailed_results = {}

    for model_name, model in fitted_models.items():
        threshold = thresholds.get(model_name, 0.5)
        result = evaluate_model(model, X_test, y_test, threshold)
        detailed_results[model_name] = result

        summary_rows.append(
            {
                "Model": model_name,
                "threshold": threshold,
                **result["metrics"],
            }
        )

    summary = pd.DataFrame(summary_rows).set_index("Model")
    return summary, detailed_results


def predict_churn(model, customers, threshold=0.5):
    """Predict churn for unlabelled customers using a fitted pipeline."""
    if customers.empty:
        raise ValueError("No customers were provided.")
    missing_columns = [
        column for column in RAW_FEATURE_COLUMNS
        if column not in customers.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Customer data is missing raw columns: {missing_columns}"
        )
    _check_threshold(threshold)

    prepared = add_ml_features(
        _coerce_predictors(customers[RAW_FEATURE_COLUMNS])
    )
    probabilities = model.predict_proba(prepared[FEATURE_COLUMNS])[:, 1]
    assert len(probabilities) == len(customers), "Prediction count differs."

    return pd.DataFrame(
        {
            "churn_probability": probabilities,
            "churn_prediction": (probabilities > threshold).astype(int),
        },
        index=customers.index,
    )
