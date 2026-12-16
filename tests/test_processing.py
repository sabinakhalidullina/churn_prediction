"""Stage 4. Check cleaning, feature calculations and error handling"""

import pandas as pd
import pytest

from src.data_processor import DataProcessor


@pytest.fixture
def customer():
    """Return a sample with known monthly costs and support usage"""
    return pd.DataFrame([dict(CustomerID=1, Age=30, Gender="Female", Tenure=12, Usage_Frequency=14, Support_Calls=6, Payment_Delay=0, Subscription_Type="Standard", Contract_Length="Annual", Total_Spend=600, Last_Interaction=2, Churn=1)])


def test_duplicates(customer):
    """Ignore differences in database row identifiers"""
    raw = pd.concat([customer, customer], ignore_index=True)
    raw["record_id"] = [1, 2]
    assert DataProcessor().clean(raw)["record_id"].tolist() == [1]


def test_empty_row(customer):
    """Keep the real customer when a blank row is present"""
    raw = customer.reindex([0, 1])
    assert DataProcessor().clean(raw)["CustomerID"].tolist() == [1]


def test_missing_label(customer):
    """Keep a zero label and discard only the missing label"""
    raw = pd.concat([customer.assign(Churn=0), customer.assign(CustomerID=2, Churn=float("nan"))])
    assert DataProcessor().clean(raw)["Churn"].tolist() == [0]


def test_monthly_rates(customer):
    """Check 600 / 12 and 6 / 12 independently of the source code"""
    row = DataProcessor().transform(customer).iloc[0]
    assert row["spend_per_month"] == 50
    assert row["calls_per_month"] == 0.5


@pytest.mark.parametrize("contract, months", [("Monthly", 1), ("Quarterly", 3), ("Annual", 12)])
def test_contract(customer, contract, months):
    """Check all three subscription durations"""
    result = DataProcessor().transform(customer.assign(Contract_Length=contract))
    assert result.loc[0, "contract_months"] == months


def test_age_boundary(customer):
    """Check the boundary between the first two age groups"""
    raw = pd.concat([customer, customer.assign(CustomerID=2, Age=31)])
    assert DataProcessor().transform(raw)["age_group"].tolist() == ["18-30", "31-40"]


def test_missing_column(customer):
    """Identify the missing column by name"""
    with pytest.raises(KeyError, match="Age"):
        DataProcessor().clean(customer.drop(columns="Age"))


def test_empty_table():
    """Reject an empty input table"""
    with pytest.raises(ValueError, match="Empty"):
        DataProcessor().clean(pd.DataFrame())


def test_invalid_label(customer):
    """Reject nonbinary labels before integer conversion"""
    with pytest.raises(ValueError, match="Churn"):
        DataProcessor().clean(customer.assign(Churn=0.5))


def test_zero_tenure(customer):
    """Prevent division by zero"""
    with pytest.raises(ValueError, match="Tenure"):
        DataProcessor().transform(customer.assign(Tenure=0))


def test_missing_database(tmp_path):
    """Explain how to rebuild a missing database"""
    with pytest.raises(FileNotFoundError, match="database.py"):
        DataProcessor(tmp_path / "missing.db").run()


def test_separate_splits():
    """Prohibit mixing training and test rows"""
    with pytest.raises(ValueError, match="train or test"):
        DataProcessor().load(None)
