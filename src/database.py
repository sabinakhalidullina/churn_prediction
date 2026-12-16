import csv
import sqlite3
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DB_PATH = PROJECT_ROOT / "database" / "churn.db"

# Groups smaller than this are too small to compare fairly.
MIN_GROUP_SIZE = 30

# CSV columns, grouped by the type of value they hold.
INTEGER_COLUMNS = [
    "CustomerID", "Age", "Tenure", "Usage Frequency", "Support Calls",
    "Payment Delay", "Last Interaction", "Churn",
]
FLOAT_COLUMNS = ["Total Spend"]
TEXT_COLUMNS = ["Gender", "Subscription Type", "Contract Length"]
ALL_COLUMNS = INTEGER_COLUMNS + FLOAT_COLUMNS + TEXT_COLUMNS

# Values in a CSV file that mean "no data" (stored as NULL).
MISSING_VALUES = {"", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null", "None"}



CREATE_PROFILE = """
CREATE TABLE Customer_Profile (
    record_id    INTEGER PRIMARY KEY,
    CustomerID   INTEGER CHECK (CustomerID >= 0),
    source_split TEXT NOT NULL CHECK (source_split IN ('train', 'test')),
    Age          INTEGER CHECK (Age >= 0),
    Gender       TEXT
)
"""

CREATE_BEHAVIOR = """
CREATE TABLE Customer_Behavior (
    record_id         INTEGER PRIMARY KEY,
    Tenure            INTEGER CHECK (Tenure >= 0),
    Usage_Frequency   INTEGER CHECK (Usage_Frequency >= 0),
    Support_Calls     INTEGER CHECK (Support_Calls >= 0),
    Payment_Delay     INTEGER CHECK (Payment_Delay >= 0),
    Subscription_Type TEXT,
    Contract_Length   TEXT,
    Total_Spend       REAL CHECK (Total_Spend >= 0),
    Last_Interaction  INTEGER CHECK (Last_Interaction >= 0),
    Churn             INTEGER CHECK (Churn IN (0, 1)),
    FOREIGN KEY (record_id) REFERENCES Customer_Profile (record_id)
)
"""

# All customers: both tables joined back together.
COMBINED_QUERY = """
SELECT p.record_id, p.CustomerID, p.source_split, p.Age, p.Gender,
       b.Tenure, b.Usage_Frequency, b.Support_Calls, b.Payment_Delay,
       b.Subscription_Type, b.Contract_Length, b.Total_Spend,
       b.Last_Interaction, b.Churn
FROM Customer_Profile AS p
JOIN Customer_Behavior AS b ON p.record_id = b.record_id
ORDER BY p.record_id
"""

# Research question 1: tenure, usage and recent interaction.
ENGAGEMENT_QUERY = """
SELECT
    CASE WHEN b.Tenure <= 6 THEN 'Short tenure'
         WHEN b.Tenure <= 18 THEN 'Medium tenure'
         ELSE 'Long tenure' END AS Tenure_Group,
    CASE WHEN b.Usage_Frequency <= 10 THEN 'Low usage'
         WHEN b.Usage_Frequency <= 20 THEN 'Medium usage'
         ELSE 'High usage' END AS Usage_Group,
    CASE WHEN b.Last_Interaction <= 7 THEN 'Recent interaction'
         WHEN b.Last_Interaction <= 15 THEN 'Moderate inactivity'
         ELSE 'Long inactivity' END AS Interaction_Group,
    COUNT(*) AS Total_Customers,
    SUM(b.Churn) AS Churned_Customers,
    ROUND(AVG(b.Churn) * 100, 2) AS Churn_Rate_Percent
FROM Customer_Behavior AS b
JOIN Customer_Profile AS p ON b.record_id = p.record_id
WHERE p.source_split = 'train'
  AND b.Churn IS NOT NULL
  AND b.Tenure IS NOT NULL
  AND b.Usage_Frequency IS NOT NULL
  AND b.Last_Interaction IS NOT NULL
GROUP BY Tenure_Group, Usage_Group, Interaction_Group
ORDER BY Churn_Rate_Percent DESC, Total_Customers DESC,
         Tenure_Group, Usage_Group, Interaction_Group
"""

# Research question 2: support calls and payment delay.
SERVICE_PAYMENT_QUERY = """
SELECT
    CASE WHEN b.Support_Calls <= 2 THEN 'Low support calls'
         WHEN b.Support_Calls <= 5 THEN 'Medium support calls'
         ELSE 'High support calls' END AS Support_Level,
    CASE WHEN b.Payment_Delay <= 5 THEN 'Short payment delay'
         WHEN b.Payment_Delay <= 15 THEN 'Medium payment delay'
         ELSE 'Long payment delay' END AS Payment_Delay_Level,
    COUNT(*) AS Total_Customers,
    SUM(b.Churn) AS Churned_Customers,
    ROUND(AVG(b.Churn) * 100, 2) AS Churn_Rate_Percent
FROM Customer_Behavior AS b
JOIN Customer_Profile AS p ON b.record_id = p.record_id
WHERE p.source_split = 'train'
  AND b.Churn IS NOT NULL
  AND b.Support_Calls IS NOT NULL
  AND b.Payment_Delay IS NOT NULL
GROUP BY Support_Level, Payment_Delay_Level
ORDER BY Churn_Rate_Percent DESC, Total_Customers DESC,
         Support_Level, Payment_Delay_Level
"""

# Research question 3: subscription type, contract length and value.
SUBSCRIPTION_QUERY = """
SELECT
    b.Subscription_Type,
    b.Contract_Length,
    COUNT(*) AS Total_Customers,
    SUM(b.Churn) AS Churned_Customers,
    ROUND(AVG(b.Churn) * 100, 2) AS Churn_Rate_Percent,
    ROUND(AVG(b.Total_Spend), 2) AS Average_Total_Spend,
    ROUND(AVG(b.Tenure), 2) AS Average_Tenure
FROM Customer_Behavior AS b
JOIN Customer_Profile AS p ON b.record_id = p.record_id
WHERE p.source_split = 'train'
  AND b.Churn IS NOT NULL
  AND b.Subscription_Type IS NOT NULL
  AND b.Contract_Length IS NOT NULL
  AND b.Total_Spend IS NOT NULL
  AND b.Tenure IS NOT NULL
GROUP BY b.Subscription_Type, b.Contract_Length
ORDER BY Churn_Rate_Percent DESC, Total_Customers DESC,
         b.Subscription_Type, b.Contract_Length
"""



def clean_value(column, value):
    """Convert one CSV value to the correct type, or raise ValueError."""
    if value is None:
        return None

    # Strip spaces first, so " NA " also counts as missing.
    value = value.strip()
    if value in MISSING_VALUES:
        return None

    if column in TEXT_COLUMNS:
        return value

    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"'{column}' has a non-numeric value: {value!r}")

    # This comparison is False for negative numbers, infinity and NaN.
    if not 0 <= number < float("inf"):
        raise ValueError(f"'{column}' has an invalid number: {value!r}")

    if column in FLOAT_COLUMNS:
        return number

    # Floats cannot store whole numbers above 2**53 exactly.
    if not number.is_integer() or number > 2**53:
        raise ValueError(f"'{column}' needs a whole number, got {value!r}")

    if column == "Churn" and number not in (0, 1):
        raise ValueError(f"'Churn' must be 0 or 1, got {value!r}")

    return int(number)


def read_csv_file(path):
    """Read one CSV file and return a list of cleaned rows (dictionaries)."""
    if not path.is_file():
        raise FileNotFoundError(f"CSV file was not found: {path}")

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(ALL_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")

        rows = []
        for row in reader:
            cleaned = {col: clean_value(col, row[col]) for col in ALL_COLUMNS}
            # Skip rows where every field is empty (for example ",,,,").
            if any(value is not None for value in cleaned.values()):
                rows.append(cleaned)

    if not rows:
        raise ValueError(f"{path.name} contains no data rows.")

    ids = [row["CustomerID"] for row in rows if row["CustomerID"] is not None]
    if len(ids) != len(set(ids)):
        print(f"WARNING: {path.name} has duplicated CustomerID values.")

    return rows


def load_raw_data():
    """Read the train and test files and label where each row came from."""
    all_rows = []
    for split in ("train", "test"):
        for row in read_csv_file(RAW_DIR / f"churn_{split}.csv"):
            row["source_split"] = split
            # CustomerID repeats across files, so we create our own key.
            row["record_id"] = len(all_rows) + 1
            all_rows.append(row)

    # Sanity check: both files must be present in the combined data.
    splits = {row["source_split"] for row in all_rows}
    assert splits == {"train", "test"}, "Train or test records are missing."

    record_ids = [row["record_id"] for row in all_rows]
    assert len(record_ids) == len(set(record_ids)), "record_id must be unique."
    return all_rows



def rebuild_database(connection, rows):
    """Recreate both tables. If anything fails, keep the old database."""
    try:
        connection.execute("BEGIN")

        # The child table must be dropped first because of the foreign key.
        connection.execute("DROP TABLE IF EXISTS Customer_Behavior")
        connection.execute("DROP TABLE IF EXISTS Customer_Profile")
        connection.execute(CREATE_PROFILE)
        connection.execute(CREATE_BEHAVIOR)

        # Each ":name" is filled from the matching key of a row dictionary.
        connection.executemany(
            """
            INSERT INTO Customer_Profile
            VALUES (:record_id, :CustomerID, :source_split, :Age, :Gender)
            """,
            rows,
        )
        # Some CSV names contain spaces, so these placeholders use "?".
        connection.executemany(
            "INSERT INTO Customer_Behavior VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (
                    row["record_id"], row["Tenure"], row["Usage Frequency"],
                    row["Support Calls"], row["Payment Delay"],
                    row["Subscription Type"], row["Contract Length"],
                    row["Total Spend"], row["Last Interaction"], row["Churn"],
                )
                for row in rows
            ),
        )

        connection.execute(
            "CREATE INDEX idx_profile_source_split "
            "ON Customer_Profile (source_split)"
        )
        connection.execute(
            "CREATE INDEX idx_profile_customer_id "
            "ON Customer_Profile (CustomerID)"
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def verify_database(connection, expected_rows):
    """Check that every row was saved and the database is healthy."""
    for table in ("Customer_Profile", "Customer_Behavior"):
        count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if count != expected_rows:
            raise RuntimeError(f"{table}: {count} rows, not {expected_rows}")

    joined = connection.execute(
        "SELECT COUNT(*) FROM Customer_Profile "
        "JOIN Customer_Behavior USING (record_id)"
    ).fetchone()[0]
    if joined != expected_rows:
        raise RuntimeError("Some rows have no partner in the other table.")

    if connection.execute("PRAGMA foreign_key_check").fetchall():
        raise RuntimeError("Foreign key violations were found.")

    if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise RuntimeError("The SQLite integrity check failed.")



def export_query(connection, query, file_name, min_group_size=None):
    """Run a query and save the result as a CSV file.

    If min_group_size is given, smaller groups are left out.
    """
    cursor = connection.execute(query)
    headers = [column[0] for column in cursor.description]
    rows = cursor.fetchall()

    if min_group_size is not None:
        position = headers.index("Total_Customers")
        kept = [row for row in rows if row[position] >= min_group_size]
        if len(kept) < len(rows):
            print(f"{file_name}: left out {len(rows) - len(kept)} small group(s)")
        rows = kept

    path = PROCESSED_DIR / file_name
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)

    print(f"Saved {file_name} ({len(rows):,} rows)")


def main():
    """Run the whole Stage 1 workflow."""
    # Read and check the files before touching the database.
    rows = load_raw_data()
    print(f"Loaded {len(rows):,} rows")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # isolation_level=None lets us control BEGIN and COMMIT ourselves.
    connection = sqlite3.connect(DB_PATH, isolation_level=None)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        rebuild_database(connection, rows)
        verify_database(connection, len(rows))

        export_query(connection, COMBINED_QUERY, "churn_combined.csv")
        analyses = [
            (ENGAGEMENT_QUERY, "engagement_churn_analysis.csv"),
            (SERVICE_PAYMENT_QUERY, "service_payment_analysis.csv"),
            (SUBSCRIPTION_QUERY, "subscription_value_analysis.csv"),
        ]
        for query, file_name in analyses:
            export_query(connection, query, file_name, MIN_GROUP_SIZE)
    finally:
        connection.close()

    print("Stage 1 completed successfully.")


if __name__ == "__main__":
    main()
