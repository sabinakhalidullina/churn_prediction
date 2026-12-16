"""Stage 2: data cleaning, diagnostics and feature engineering.

The functions here take the customer data produced by Stage 1
(``database/churn.db``), clean it with pandas and add new features.

Each function receives a DataFrame and returns a *new* DataFrame, so it
never changes its input. This keeps the functions easy to unit-test.

Encoding of categories and scaling of numbers is deliberately NOT done
here: by the project rules it must happen inside the scikit-learn
Pipeline after the train/test split (Stage 6), otherwise data leaks.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "churn.db"

# Columns that describe a customer (everything except technical keys).
FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Tenure",
    "Usage_Frequency",
    "Support_Calls",
    "Payment_Delay",
    "Subscription_Type",
    "Contract_Length",
    "Total_Spend",
    "Last_Interaction",
]
TARGET_COLUMN = "Churn"

INTEGER_COLUMNS = [
    "Age",
    "Tenure",
    "Usage_Frequency",
    "Support_Calls",
    "Payment_Delay",
    "Last_Interaction",
    "Churn",
]
FLOAT_COLUMNS = ["Total_Spend"]
NUMERIC_COLUMNS = [c for c in INTEGER_COLUMNS if c != TARGET_COLUMN] + FLOAT_COLUMNS
CATEGORICAL_COLUMNS = ["Gender", "Subscription_Type", "Contract_Length"]

CONTRACT_MONTHS = {"Monthly": 1, "Quarterly": 3, "Annual": 12}

AGE_BINS = [17, 30, 40, 50, 65]
AGE_LABELS = ["18-30", "31-40", "41-50", "51-65"]


# ==================================================
# 1. LOAD DATA FROM THE STAGE 1 DATABASE
# ==================================================

def load_from_database(
    db_path: str | Path = DB_PATH, split: str | None = "train"
) -> pd.DataFrame:
    """Join the two Stage 1 tables with SQL and return one DataFrame.

    Args:
        db_path: Path to the SQLite database created by ``database.py``.
        split: ``"train"``, ``"test"`` or ``None`` for both.

    Returns:
        One row per customer record with profile and behaviour columns.

    Raises:
        FileNotFoundError: If the database file does not exist.
        ValueError: If ``split`` is not a valid value.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Run src/database.py first."
        )
    if split not in ("train", "test", None):
        raise ValueError("split must be 'train', 'test' or None.")

    query = """
        SELECT p.record_id, p.CustomerID, p.source_split,
               p.Age, p.Gender,
               b.Tenure, b.Usage_Frequency, b.Support_Calls,
               b.Payment_Delay, b.Subscription_Type, b.Contract_Length,
               b.Total_Spend, b.Last_Interaction, b.Churn
        FROM Customer_Profile AS p
        JOIN Customer_Behavior AS b ON p.record_id = b.record_id
    """
    params: tuple = ()
    if split is not None:
        query += " WHERE p.source_split = ?"
        params = (split,)

    try:
        with closing(sqlite3.connect(db_path)) as connection:
            df = pd.read_sql_query(query, connection, params=params)
    except sqlite3.DatabaseError as error:
        raise RuntimeError(f"Could not read the database: {error}") from error

    if df.empty:
        raise ValueError(f"The query returned no rows for split={split!r}.")
    return df


def check_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise an error if any of ``columns`` is missing from ``df``.

    Args:
        df: DataFrame to check.
        columns: Column names that must be present.

    Raises:
        KeyError: If one or more columns are missing.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")


# ==================================================
# 2. DIAGNOSE DATA QUALITY
# ==================================================

def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column.

    Args:
        df: Data to inspect.

    Returns:
        A table with ``missing`` and ``missing_pct`` per column.
    """
    missing = df.isna().sum()
    return pd.DataFrame(
        {"missing": missing, "missing_pct": (missing / len(df) * 100).round(4)}
    )


def count_outliers_iqr(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> pd.Series:
    """Count values outside [Q1 - factor*IQR, Q3 + factor*IQR] per column.

    Args:
        df: Data to inspect.
        columns: Numeric columns to check.
        factor: IQR multiplier (1.5 is the usual boxplot rule).

    Returns:
        Number of outliers in each column.
    """
    check_columns(df, columns)
    numeric = df[columns]
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    outside = (numeric < q1 - factor * iqr) | (numeric > q3 + factor * iqr)
    return outside.sum().rename("outliers")


# ==================================================
# 3. CLEAN
# ==================================================

def drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows where every feature column and the target are missing.

    Args:
        df: Data that may contain completely empty records.

    Returns:
        A copy without the empty records.
    """
    check_columns(df, FEATURE_COLUMNS + [TARGET_COLUMN])
    empty = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().all(axis=1)
    return df.loc[~empty].reset_index(drop=True)


def drop_rows_without_target(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows whose ``Churn`` value is missing (cannot be learned from).

    Args:
        df: Data to clean.

    Returns:
        A copy that only contains rows with a known target.
    """
    check_columns(df, [TARGET_COLUMN])
    return df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove fully duplicated customer records.

    Technical keys (``record_id``) are ignored when comparing rows, because
    they are unique by construction and would hide real duplicates.

    Args:
        df: Data to clean.

    Returns:
        A copy without duplicated records.
    """
    subset = [c for c in df.columns if c != "record_id"]
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column its proper type.

    Integers become ``int64``, ``Total_Spend`` becomes ``float64`` and the
    text columns become pandas ``category``.

    Args:
        df: Data without missing values in the converted columns.

    Returns:
        A copy with corrected types.

    Raises:
        ValueError: If a numeric column still contains missing values.
    """
    check_columns(df, INTEGER_COLUMNS + FLOAT_COLUMNS + CATEGORICAL_COLUMNS)
    out = df.copy()
    for column in INTEGER_COLUMNS:
        if out[column].isna().any():
            raise ValueError(
                f"Column '{column}' has missing values; clean them first."
            )
        out[column] = out[column].astype("int64")
    # CustomerID is read as float when the raw data had an empty row.
    if "CustomerID" in out.columns and out["CustomerID"].notna().all():
        out["CustomerID"] = out["CustomerID"].astype("int64")
    for column in FLOAT_COLUMNS:
        out[column] = out[column].astype("float64")
    for column in CATEGORICAL_COLUMNS:
        out[column] = out[column].astype("category")
    return out


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run all cleaning steps in order.

    Args:
        df: Raw joined data from ``load_from_database``.

    Returns:
        Clean data ready for feature engineering.
    """
    if df.empty:
        raise ValueError("Cannot clean an empty DataFrame.")
    out = drop_empty_rows(df)
    out = drop_rows_without_target(out)
    out = remove_duplicates(out)
    out = fix_dtypes(out)
    assert out[FEATURE_COLUMNS + [TARGET_COLUMN]].notna().all().all(), (
        "Missing values remain after cleaning."
    )
    assert set(out[TARGET_COLUMN].unique()) <= {0, 1}, "Churn must be 0 or 1."
    return out


# ==================================================
# 4. FEATURE ENGINEERING
# ==================================================

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engagement and value features.

    New columns:
        - ``spend_per_month``: Total_Spend / Tenure.
        - ``calls_per_month``: Support_Calls / Tenure.
        - ``contract_months``: Monthly=1, Quarterly=3, Annual=12.
        - ``age_group``: 18-30, 31-40, 41-50, 51-65.

    Args:
        df: Clean data from ``clean_data``.

    Returns:
        A copy with the new columns.

    Raises:
        ValueError: If an unknown contract type is found.
    """
    check_columns(
        df, ["Tenure", "Total_Spend", "Support_Calls", "Contract_Length", "Age"]
    )
    out = df.copy()

    # Tenure is at least 1 in this data; the guard avoids division by zero.
    tenure = out["Tenure"].replace(0, np.nan)
    out["spend_per_month"] = (out["Total_Spend"] / tenure).round(2)
    out["calls_per_month"] = (out["Support_Calls"] / tenure).round(3)

    contract = out["Contract_Length"].astype("string")
    unknown = set(contract.dropna().unique()) - set(CONTRACT_MONTHS)
    if unknown:
        raise ValueError(f"Unknown contract types: {sorted(unknown)}")
    out["contract_months"] = contract.map(CONTRACT_MONTHS).astype("int64")

    out["age_group"] = pd.cut(out["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    return out


# ==================================================
# 5. RESHAPING HELPERS (pivot / melt / groupby)
# ==================================================

def churn_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Churn rate and customer count per value of ``column`` (groupby).

    Args:
        df: Clean data.
        column: Column to group by.

    Returns:
        A table with ``customers`` and ``churn_rate_pct``.
    """
    check_columns(df, [column, TARGET_COLUMN])
    return (
        df.groupby(column, observed=True)[TARGET_COLUMN]
        .agg(customers="size", churn_rate_pct="mean")
        .assign(churn_rate_pct=lambda t: (t["churn_rate_pct"] * 100).round(2))
    )


def churn_rate_pivot(df: pd.DataFrame, index: str, columns: str) -> pd.DataFrame:
    """Churn rate (%) for every combination of two columns (pivot table).

    Args:
        df: Clean data.
        index: Column for the rows.
        columns: Column for the columns.

    Returns:
        A pivot table of churn rates in percent.
    """
    check_columns(df, [index, columns, TARGET_COLUMN])
    pivot = df.pivot_table(
        values=TARGET_COLUMN, index=index, columns=columns,
        aggfunc="mean", observed=True,
    )
    return (pivot * 100).round(2)


def to_long_format(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Melt numeric columns into (feature, value) pairs, keeping ``Churn``.

    Useful for drawing one boxplot per feature in a single figure.

    Args:
        df: Clean data.
        value_columns: Columns to melt.

    Returns:
        Long-format data with ``Churn``, ``feature`` and ``value`` columns.
    """
    check_columns(df, value_columns + [TARGET_COLUMN])
    return df.melt(
        id_vars=[TARGET_COLUMN], value_vars=value_columns,
        var_name="feature", value_name="value",
    )
