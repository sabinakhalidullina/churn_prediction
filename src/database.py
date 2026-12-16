from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ==================================================
# 1. PROJECT PATHS, COLUMNS AND ANALYSIS SETTINGS
# ==================================================

# The script lives in <project root>/<subfolder>/, so go up two levels.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATABASE_DIR = PROJECT_ROOT / "database"

# Input files.
TRAIN_PATH = RAW_DATA_DIR / "churn_train.csv"
TEST_PATH = RAW_DATA_DIR / "churn_test.csv"

# Output files.
DB_PATH = DATABASE_DIR / "churn.db"
COMBINED_DATA_PATH = PROCESSED_DATA_DIR / "churn_combined.csv"
ENGAGEMENT_PATH = PROCESSED_DATA_DIR / "engagement_churn_analysis.csv"
SERVICE_PAYMENT_PATH = PROCESSED_DATA_DIR / "service_payment_analysis.csv"
SUBSCRIPTION_PATH = PROCESSED_DATA_DIR / "subscription_value_analysis.csv"

# Raw CSV column name -> database column name (single source of truth).
RAW_TO_DB_COLUMNS = {
    "CustomerID": "CustomerID",
    "Age": "Age",
    "Gender": "Gender",
    "Tenure": "Tenure",
    "Usage Frequency": "Usage_Frequency",
    "Support Calls": "Support_Calls",
    "Payment Delay": "Payment_Delay",
    "Subscription Type": "Subscription_Type",
    "Contract Length": "Contract_Length",
    "Total Spend": "Total_Spend",
    "Last Interaction": "Last_Interaction",
    "Churn": "Churn",
}

EXPECTED_COLUMNS = list(RAW_TO_DB_COLUMNS)

# Raw columns that must be whole numbers / decimal numbers. Missing values
# are allowed (they are stored as NULL); non-numeric text is rejected.
INTEGER_COLUMNS = [
    "CustomerID",
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Last Interaction",
    "Churn",
]
FLOAT_COLUMNS = ["Total Spend"]
NUMERIC_COLUMNS = INTEGER_COLUMNS + FLOAT_COLUMNS

# Text columns: surrounding whitespace is trimmed and blank strings become
# NULL, so " Male " and "Male" cannot end up as separate GROUP BY categories.
TEXT_COLUMNS = ["Gender", "Subscription Type", "Contract Length"]

# Integers above 2**53 cannot be stored exactly in a float, and pandas reads
# an integer column that contains a missing value as float.
MAX_SAFE_INTEGER = 2**53

# Column order of each table. The INSERT statements and the DataFrames are
# both built from these lists, so their order can never drift apart.
PROFILE_COLUMNS = [
    "record_id",
    "CustomerID",
    "source_split",
    "Age",
    "Gender",
]

BEHAVIOR_COLUMNS = [
    "record_id",
    "Tenure",
    "Usage_Frequency",
    "Support_Calls",
    "Payment_Delay",
    "Subscription_Type",
    "Contract_Length",
    "Total_Spend",
    "Last_Interaction",
    "Churn",
]

# Database columns holding integers (used to keep CSV exports free of
# values such as "1.0" when a column contains NULLs).
INTEGER_DB_COLUMNS = ["record_id"] + [
    RAW_TO_DB_COLUMNS[column] for column in INTEGER_COLUMNS
]

# Groups with fewer customers than this are left out of the analysis exports
# because their churn rates are too noisy to compare. The number of omitted
# groups and customers is logged on every run. Set to 1 to keep every group.
MIN_GROUP_SIZE = 30


@dataclass(frozen=True)
class SegmentRule:
    """Turn one numeric Customer_Behavior column into labelled groups.

    ``bands`` lists (inclusive upper limit, label) pairs in ascending
    order; values above the last limit receive ``top_label``.

    Attributes:
        column: Customer_Behavior column to group (database name).
        alias: Name of the group column in the query output.
        bands: Ascending (upper limit, label) pairs.
        top_label: Label for values above the highest band limit.
    """

    column: str
    alias: str
    bands: tuple[tuple[int, str], ...]
    top_label: str

    def __post_init__(self) -> None:
        """Check that the band limits are strictly ascending.

        Raises:
            ValueError: If the limits are unsorted or repeated.
        """
        limits = [upper for upper, _ in self.bands]
        if limits != sorted(set(limits)):
            raise ValueError(
                f"Band limits for {self.column} must be strictly ascending."
            )

    def to_sql(self) -> str:
        """Build the SQL ``CASE`` expression for this rule.

        Returns:
            A CASE expression that refers to the table alias ``b``.
        """
        # One WHEN branch per band, checked from the lowest limit upwards.
        branches = " ".join(
            f"WHEN b.{self.column} <= {upper} THEN '{label}'"
            for upper, label in self.bands
        )
        return (
            f"CASE {branches} ELSE '{self.top_label}' END "
            f"AS {self.alias}"
        )


# Research question 1: tenure, usage and recent interaction.
ENGAGEMENT_RULES = (
    SegmentRule(
        column="Tenure",
        alias="Tenure_Group",
        bands=((6, "Short tenure"), (18, "Medium tenure")),
        top_label="Long tenure",
    ),
    SegmentRule(
        column="Usage_Frequency",
        alias="Usage_Group",
        bands=((10, "Low usage"), (20, "Medium usage")),
        top_label="High usage",
    ),
    SegmentRule(
        column="Last_Interaction",
        alias="Interaction_Group",
        bands=((7, "Recent interaction"), (15, "Moderate inactivity")),
        top_label="Long inactivity",
    ),
)

# Research question 2: support calls and payment delay.
SERVICE_PAYMENT_RULES = (
    SegmentRule(
        column="Support_Calls",
        alias="Support_Level",
        bands=((2, "Low support calls"), (5, "Medium support calls")),
        top_label="High support calls",
    ),
    SegmentRule(
        column="Payment_Delay",
        alias="Payment_Delay_Level",
        bands=((5, "Short payment delay"), (15, "Medium payment delay")),
        top_label="Long payment delay",
    ),
)


# ==================================================
# 2. VALIDATE AND LOAD RAW DATA
# ==================================================

def validate_and_clean(
    dataframe: pd.DataFrame, file_name: str
) -> pd.DataFrame:
    """Check one raw CSV and return a cleaned copy with proper dtypes.

    Hard errors: missing columns, empty file, non-numeric values in numeric
    columns, non-whole or unsafely large numbers in integer columns,
    negative numbers, and Churn values other than 0 or 1. Missing values
    are allowed (they become NULL). Text columns are trimmed and blank
    strings become NULL. Duplicate CustomerIDs inside one file only raise
    a warning.

    Args:
        dataframe: Raw data exactly as read from the CSV file.
        file_name: File name, used in error and log messages.

    Returns:
        A copy with only the expected columns, integer columns as
        nullable ``Int64`` and text columns trimmed.

    Raises:
        ValueError: If a required column is missing or the data is invalid.
    """
    # All required columns must be present.
    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{file_name} is missing required columns: {missing_columns}"
        )

    if dataframe.empty:
        raise ValueError(f"{file_name} contains no data rows.")

    # Keep only the expected columns (drops stray index columns, etc.).
    cleaned = dataframe[EXPECTED_COLUMNS].copy()

    # Numeric columns: check type, range and whole-number rules.
    for column in NUMERIC_COLUMNS:
        # Unparseable text becomes NaN here and is caught just below.
        numeric = pd.to_numeric(cleaned[column], errors="coerce")

        non_numeric = numeric.isna() & cleaned[column].notna()
        if non_numeric.any():
            raise ValueError(
                f"{file_name}: column '{column}' contains "
                f"{int(non_numeric.sum())} non-numeric value(s)."
            )

        if np.isinf(numeric).any():
            raise ValueError(
                f"{file_name}: column '{column}' contains infinite values."
            )

        if (numeric < 0).any():
            raise ValueError(
                f"{file_name}: column '{column}' contains "
                f"{int((numeric < 0).sum())} negative value(s)."
            )

        if column in INTEGER_COLUMNS:
            # Integer columns must hold whole numbers only.
            if (numeric.dropna() % 1 != 0).any():
                raise ValueError(
                    f"{file_name}: column '{column}' must contain whole "
                    "numbers only."
                )

            # Larger values would already have lost precision as floats.
            if (numeric.abs() > MAX_SAFE_INTEGER).any():
                raise ValueError(
                    f"{file_name}: column '{column}' contains integers "
                    f"larger than {MAX_SAFE_INTEGER:,}, which cannot be "
                    "read exactly."
                )

        if column == "Churn" and not numeric.dropna().isin([0, 1]).all():
            raise ValueError(
                f"{file_name}: column 'Churn' must contain only 0 or 1."
            )

        # Nullable Int64 keeps missing values without turning ints to floats.
        cleaned[column] = (
            numeric.astype("Int64") if column in INTEGER_COLUMNS else numeric
        )

    # Text columns: trim whitespace and turn blank strings into NULL.
    for column in TEXT_COLUMNS:
        original = cleaned[column].astype("string")
        stripped = original.str.strip()

        trimmed = int((original.notna() & (original != stripped)).sum())
        if trimmed:
            logger.info(
                "%s: trimmed whitespace in %s '%s' value(s) "
                "(blank values become NULL).",
                file_name,
                f"{trimmed:,}",
                column,
            )

        # Empty strings are missing values, not a category of their own.
        cleaned[column] = stripped.mask((stripped == "").fillna(False))

    # Duplicates are only a warning: train and test IDs may overlap.
    duplicate_ids = int(cleaned["CustomerID"].dropna().duplicated().sum())
    if duplicate_ids:
        logger.warning(
            "WARNING: %s contains %s duplicated CustomerID value(s).",
            file_name,
            f"{duplicate_ids:,}",
        )

    rows_with_missing = int(cleaned.isna().any(axis=1).sum())
    if rows_with_missing:
        logger.info(
            "%s: %s row(s) contain missing values (stored as NULL).",
            file_name,
            f"{rows_with_missing:,}",
        )

    return cleaned


def read_raw_csv(path: Path, description: str) -> pd.DataFrame:
    """Read one raw CSV file and validate it.

    Args:
        path: Location of the CSV file.
        description: Short name of the file, used in the error message.

    Returns:
        The validated and cleaned data (see ``validate_and_clean``).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{description} CSV was not found: {path}")

    return validate_and_clean(pd.read_csv(path), path.name)


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load both raw CSV files, validate them and build the combined frame.

    Returns:
        The cleaned train frame, the cleaned test frame and a combined
        frame with a ``source_split`` column and a unique ``record_id``.
    """
    train_df = read_raw_csv(TRAIN_PATH, "Training")
    test_df = read_raw_csv(TEST_PATH, "Testing")

    # Remember which file each row came from.
    train_df["source_split"] = "train"
    test_df["source_split"] = "test"

    # record_id is the table key: CustomerID repeats across the two files.
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    combined_df.insert(0, "record_id", range(1, len(combined_df) + 1))

    return train_df, test_df, combined_df


# ==================================================
# 3. PREPARE DATA FOR THE TWO DATABASE TABLES
# ==================================================

def to_sql_ready(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas missing values to Python None (SQLite NULL).

    Args:
        dataframe: Frame that may contain ``NaN`` or ``pd.NA`` values.

    Returns:
        An object-typed frame in which every missing value is ``None``.
    """
    return dataframe.astype(object).where(dataframe.notna(), None)


def prepare_table_data(
    combined_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate combined records into profile and behaviour tables.

    Args:
        combined_df: Combined frame from ``load_raw_data``.

    Returns:
        The profile frame and the behaviour frame, ready for INSERT.
    """
    # Rename raw CSV columns to the database column names.
    renamed_df = combined_df.rename(columns=RAW_TO_DB_COLUMNS)

    profile_df = to_sql_ready(renamed_df[PROFILE_COLUMNS])
    behavior_df = to_sql_ready(renamed_df[BEHAVIOR_COLUMNS])

    return profile_df, behavior_df


# ==================================================
# 4. CREATE DATABASE TABLES AND INDEXES
# ==================================================

def create_tables(connection: sqlite3.Connection) -> None:
    """Create the related customer profile and behaviour tables.

    Args:
        connection: Open SQLite connection.
    """
    # Parent table. CHECK constraints reject invalid values (NULL passes).
    connection.execute("""
        CREATE TABLE Customer_Profile (
            record_id INTEGER PRIMARY KEY,
            CustomerID INTEGER CHECK (CustomerID >= 0),
            source_split TEXT NOT NULL
                CHECK (source_split IN ('train', 'test')),
            Age INTEGER CHECK (Age >= 0),
            Gender TEXT
        )
    """)

    # Child table: one behaviour row per profile row (same record_id).
    connection.execute("""
        CREATE TABLE Customer_Behavior (
            record_id INTEGER PRIMARY KEY,
            Tenure INTEGER CHECK (Tenure >= 0),
            Usage_Frequency INTEGER CHECK (Usage_Frequency >= 0),
            Support_Calls INTEGER CHECK (Support_Calls >= 0),
            Payment_Delay INTEGER CHECK (Payment_Delay >= 0),
            Subscription_Type TEXT,
            Contract_Length TEXT,
            Total_Spend REAL CHECK (Total_Spend >= 0),
            Last_Interaction INTEGER CHECK (Last_Interaction >= 0),
            Churn INTEGER CHECK (Churn IN (0, 1)),
            FOREIGN KEY (record_id)
                REFERENCES Customer_Profile(record_id)
        )
    """)


def create_indexes(connection: sqlite3.Connection) -> None:
    """Create indexes after the bulk insert (faster than before it).

    Args:
        connection: Open SQLite connection.
    """
    connection.execute(
        "CREATE INDEX idx_profile_source_split "
        "ON Customer_Profile (source_split)"
    )
    connection.execute(
        "CREATE INDEX idx_profile_customer_id "
        "ON Customer_Profile (CustomerID)"
    )


# ==================================================
# 5. REBUILD DATABASE RECORDS
# ==================================================

def build_insert_sql(table: str, columns: Sequence[str]) -> str:
    """Build a parameterised INSERT statement from a column list.

    Args:
        table: Name of the target table.
        columns: Column names, in the order the values will be supplied.

    Returns:
        An ``INSERT INTO ... VALUES (?, ...)`` statement.
    """
    placeholders = ", ".join("?" for _ in columns)
    return (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({placeholders})"
    )


def rebuild_database(
    connection: sqlite3.Connection,
    profile_df: pd.DataFrame,
    behavior_df: pd.DataFrame,
) -> None:
    """Drop, recreate and refill both tables in one transaction.

    SQLite DDL is transactional, so if anything fails the rollback
    restores the previous database exactly as it was. The connection must
    have been opened with ``isolation_level=None`` so transactions are
    explicit.

    Args:
        connection: Open SQLite connection with foreign keys enabled.
        profile_df: Rows for ``Customer_Profile``.
        behavior_df: Rows for ``Customer_Behavior``.

    Raises:
        Exception: Any error is re-raised after the rollback.
    """
    try:
        connection.execute("BEGIN")

        # Drop the child table before the parent because of the foreign key.
        connection.execute("DROP TABLE IF EXISTS Customer_Behavior")
        connection.execute("DROP TABLE IF EXISTS Customer_Profile")

        create_tables(connection)

        # Bulk insert; the parent rows go in before the child rows.
        connection.executemany(
            build_insert_sql("Customer_Profile", PROFILE_COLUMNS),
            profile_df.itertuples(index=False, name=None),
        )
        connection.executemany(
            build_insert_sql("Customer_Behavior", BEHAVIOR_COLUMNS),
            behavior_df.itertuples(index=False, name=None),
        )

        create_indexes(connection)

        connection.commit()

    except Exception:
        # Undo every change made since BEGIN, then pass the error on.
        connection.rollback()
        raise


# ==================================================
# 6. VERIFY DATABASE INTEGRITY
# ==================================================

def verify_database(
    connection: sqlite3.Connection, expected_rows: dict[str, int]
) -> None:
    """Check row counts, split counts, orphans and database integrity.

    Args:
        connection: Open SQLite connection.
        expected_rows: Expected ``train``, ``test`` and ``total`` counts.

    Raises:
        RuntimeError: If any check fails.
    """
    # Row counts per table and per split.
    profile_count = connection.execute(
        "SELECT COUNT(*) FROM Customer_Profile"
    ).fetchone()[0]

    behavior_count = connection.execute(
        "SELECT COUNT(*) FROM Customer_Behavior"
    ).fetchone()[0]

    split_counts = dict(
        connection.execute("""
            SELECT source_split, COUNT(*)
            FROM Customer_Profile
            GROUP BY source_split
        """).fetchall()
    )

    # Orphan checks in both directions (LEFT JOIN finds missing partners).
    behavior_without_profile = connection.execute("""
        SELECT COUNT(*)
        FROM Customer_Behavior AS b
        LEFT JOIN Customer_Profile AS p
            ON b.record_id = p.record_id
        WHERE p.record_id IS NULL
    """).fetchone()[0]

    profile_without_behavior = connection.execute("""
        SELECT COUNT(*)
        FROM Customer_Profile AS p
        LEFT JOIN Customer_Behavior AS b
            ON p.record_id = b.record_id
        WHERE b.record_id IS NULL
    """).fetchone()[0]

    # SQLite's own consistency checks.
    foreign_key_violations = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    integrity_result = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    logger.info("")
    logger.info("Database verification")
    logger.info("---------------------")
    logger.info("Customer_Profile records: %s", f"{profile_count:,}")
    logger.info("Customer_Behavior records: %s", f"{behavior_count:,}")
    logger.info(
        "Expected records per table: %s", f"{expected_rows['total']:,}"
    )
    logger.info(
        "Train / test records: %s / %s",
        f"{split_counts.get('train', 0):,}",
        f"{split_counts.get('test', 0):,}",
    )
    logger.info(
        "Behaviour records without profile: %s", behavior_without_profile
    )
    logger.info(
        "Profile records without behaviour: %s", profile_without_behavior
    )
    logger.info("Foreign-key violations: %s", len(foreign_key_violations))
    logger.info("SQLite integrity check: %s", integrity_result)

    # Collect every failed check so the error message lists them all.
    problems = []

    if profile_count != expected_rows["total"]:
        problems.append("Customer_Profile row count is wrong")
    if behavior_count != expected_rows["total"]:
        problems.append("Customer_Behavior row count is wrong")
    if split_counts.get("train", 0) != expected_rows["train"]:
        problems.append("train row count is wrong")
    if split_counts.get("test", 0) != expected_rows["test"]:
        problems.append("test row count is wrong")
    if behavior_without_profile:
        problems.append("behaviour records without a profile exist")
    if profile_without_behavior:
        problems.append("profile records without behaviour exist")
    if foreign_key_violations:
        problems.append("foreign-key violations exist")
    if integrity_result != "ok":
        problems.append(f"SQLite integrity check reported: {integrity_result}")

    if problems:
        raise RuntimeError(
            "Database integrity verification failed: " + "; ".join(problems)
        )


# ==================================================
# 7. EXPORT HELPERS
# ==================================================

def write_csv(dataframe: pd.DataFrame, output_path: Path, label: str) -> None:
    """Write a DataFrame to CSV and log what was written.

    Args:
        dataframe: Data to export.
        output_path: Destination file.
        label: Short name used in the log message.
    """
    dataframe.to_csv(output_path, index=False)
    logger.info(
        "%s exported: %s (%s rows)", label, output_path, f"{len(dataframe):,}"
    )


def export_query(
    connection: sqlite3.Connection,
    query: str,
    output_path: Path,
    label: str,
) -> pd.DataFrame:
    """Run a grouped analysis query, drop tiny groups, export and return it.

    Groups with fewer than MIN_GROUP_SIZE customers are removed here
    rather than in SQL so the run can report exactly what was left out.

    Args:
        connection: Open SQLite connection.
        query: SQL returning a ``Total_Customers`` column.
        output_path: Destination CSV file.
        label: Short name used in log messages.

    Returns:
        The exported result (groups of at least MIN_GROUP_SIZE customers).
    """
    result_df = pd.read_sql_query(query, connection)

    # Report, then remove, groups that are too small to be reliable.
    too_small = result_df["Total_Customers"] < MIN_GROUP_SIZE
    if too_small.any():
        logger.info(
            "%s: left out %s group(s) with fewer than %s customers "
            "(%s customers in total). Set MIN_GROUP_SIZE = 1 to keep them.",
            label,
            f"{int(too_small.sum()):,}",
            MIN_GROUP_SIZE,
            f"{int(result_df.loc[too_small, 'Total_Customers'].sum()):,}",
        )
        # The query is already sorted, and filtering keeps that order.
        result_df = result_df.loc[~too_small].reset_index(drop=True)

    if result_df.empty:
        logger.warning(
            "WARNING: %s is empty (no group reached MIN_GROUP_SIZE = %s).",
            label,
            MIN_GROUP_SIZE,
        )

    write_csv(result_df, output_path, label)
    return result_df


# ==================================================
# 8. EXPORT JOINED CUSTOMER-LEVEL DATASET
# ==================================================

def export_combined_dataset(connection: sqlite3.Connection) -> pd.DataFrame:
    """Join both tables and export all customer records to one CSV.

    Args:
        connection: Open SQLite connection.

    Returns:
        The joined customer-level data.

    Raises:
        RuntimeError: If the join returns no rows.
    """
    # Build the column list from the shared constants (profile, then
    # behaviour without its duplicate record_id).
    select_list = ",\n            ".join(
        [f"p.{column}" for column in PROFILE_COLUMNS]
        + [f"b.{column}" for column in BEHAVIOR_COLUMNS[1:]]
    )

    query = f"""
        SELECT
            {select_list}
        FROM Customer_Profile AS p
        INNER JOIN Customer_Behavior AS b
            ON p.record_id = b.record_id
        ORDER BY p.record_id
    """

    combined_sql_df = pd.read_sql_query(query, connection)

    if combined_sql_df.empty:
        raise RuntimeError("The joined customer dataset is empty.")

    # Columns containing NULLs are read back as floats; restore integers so
    # the CSV shows 1 instead of 1.0.
    combined_sql_df = combined_sql_df.astype(
        {column: "Int64" for column in INTEGER_DB_COLUMNS}
    )

    logger.info("")
    logger.info("Joined dataset")
    logger.info("--------------")
    write_csv(combined_sql_df, COMBINED_DATA_PATH, "Joined dataset")
    logger.info("Shape: %s", combined_sql_df.shape)

    return combined_sql_df


# ==================================================
# 9. RESEARCH QUESTIONS 1 AND 2: SEGMENT CHURN RATES
# ==================================================

def build_segment_query(rules: Sequence[SegmentRule]) -> str:
    """Build a train-only churn-rate query grouped by the given rules.

    Args:
        rules: Segment rules that define the grouping columns.

    Returns:
        SQL returning the group labels, customer counts and churn rate.
    """
    # Pieces of the query that depend on the rules.
    group_selects = ",\n            ".join(rule.to_sql() for rule in rules)
    group_names = ", ".join(rule.alias for rule in rules)
    not_null_filters = "\n          ".join(
        f"AND b.{rule.column} IS NOT NULL" for rule in rules
    )

    # Train rows only, so the test split never influences the results.
    return f"""
        SELECT
            {group_selects},
            COUNT(*) AS Total_Customers,
            SUM(b.Churn) AS Churned_Customers,
            ROUND(AVG(b.Churn) * 100, 2) AS Churn_Rate_Percent
        FROM Customer_Behavior AS b
        INNER JOIN Customer_Profile AS p
            ON b.record_id = p.record_id
        WHERE p.source_split = 'train'
          AND b.Churn IS NOT NULL
          {not_null_filters}
        GROUP BY {group_names}
        ORDER BY
            Churn_Rate_Percent DESC,
            Total_Customers DESC,
            {group_names}
    """


def export_engagement_analysis(
    connection: sqlite3.Connection,
) -> pd.DataFrame:
    """Export research question 1: churn by tenure, usage and interaction.

    Args:
        connection: Open SQLite connection.

    Returns:
        The exported churn rates per engagement segment.
    """
    return export_query(
        connection,
        build_segment_query(ENGAGEMENT_RULES),
        ENGAGEMENT_PATH,
        "Engagement analysis",
    )


def export_service_payment_analysis(
    connection: sqlite3.Connection,
) -> pd.DataFrame:
    """Export research question 2: churn by support calls and payment delay.

    Args:
        connection: Open SQLite connection.

    Returns:
        The exported churn rates per service/payment segment.
    """
    return export_query(
        connection,
        build_segment_query(SERVICE_PAYMENT_RULES),
        SERVICE_PAYMENT_PATH,
        "Service/payment analysis",
    )


# ==================================================
# 10. RESEARCH QUESTION 3: SUBSCRIPTION AND VALUE
# ==================================================

def export_subscription_analysis(
    connection: sqlite3.Connection,
) -> pd.DataFrame:
    """Export research question 3: churn and spend by subscription.

    Args:
        connection: Open SQLite connection.

    Returns:
        The exported metrics per subscription type and contract length.
    """
    # Train rows only; average spend and tenure sit next to the churn rate.
    query = """
        SELECT
            b.Subscription_Type,
            b.Contract_Length,
            COUNT(*) AS Total_Customers,
            SUM(b.Churn) AS Churned_Customers,
            ROUND(AVG(b.Churn) * 100, 2) AS Churn_Rate_Percent,
            ROUND(AVG(b.Total_Spend), 2) AS Average_Total_Spend,
            ROUND(AVG(b.Tenure), 2) AS Average_Tenure
        FROM Customer_Behavior AS b
        INNER JOIN Customer_Profile AS p
            ON b.record_id = p.record_id
        WHERE p.source_split = 'train'
          AND b.Subscription_Type IS NOT NULL
          AND b.Contract_Length IS NOT NULL
          AND b.Total_Spend IS NOT NULL
          AND b.Tenure IS NOT NULL
          AND b.Churn IS NOT NULL
        GROUP BY
            b.Subscription_Type,
            b.Contract_Length
        ORDER BY
            Churn_Rate_Percent DESC,
            Total_Customers DESC,
            b.Subscription_Type,
            b.Contract_Length
    """

    return export_query(
        connection, query, SUBSCRIPTION_PATH, "Subscription analysis"
    )


# ==================================================
# 11. RUN THE COMPLETE STAGE 1 WORKFLOW
# ==================================================

def main() -> None:
    """Run database creation, validation and Stage 1 exports."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load and validate files before changing the database.
    train_df, test_df, combined_df = load_raw_data()

    expected_rows = {
        "train": len(train_df),
        "test": len(test_df),
        "total": len(combined_df),
    }

    logger.info("Raw datasets loaded")
    logger.info("-------------------")
    logger.info("Training rows: %s", f"{expected_rows['train']:,}")
    logger.info("Testing rows: %s", f"{expected_rows['test']:,}")
    logger.info("Combined rows: %s", f"{expected_rows['total']:,}")

    profile_df, behavior_df = prepare_table_data(combined_df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    # isolation_level=None -> no implicit transactions; rebuild_database
    # controls BEGIN / COMMIT / ROLLBACK itself.
    with closing(sqlite3.connect(DB_PATH, isolation_level=None)) as connection:
        # Foreign keys are off by default in SQLite.
        connection.execute("PRAGMA foreign_keys = ON")

        logger.info("")
        logger.info("Rebuilding database tables...")
        rebuild_database(connection, profile_df, behavior_df)

        verify_database(connection, expected_rows)

        export_combined_dataset(connection)

        logger.info("")
        logger.info("Analysis exports (training split only)")
        logger.info("--------------------------------------")
        export_engagement_analysis(connection)
        export_service_payment_analysis(connection)
        export_subscription_analysis(connection)

    logger.info("")
    logger.info("Stage 1 completed successfully.")


if __name__ == "__main__":
    main()
