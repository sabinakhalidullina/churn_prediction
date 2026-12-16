"""Stage 3. Prepare one customer split using the team's Stage 2 functions"""

from pathlib import Path

import pandas as pd

from . import processing as pr


class DataProcessor:
    """Load, clean and enrich one customer dataset at a time"""

    def __init__(self, db_path=pr.DB_PATH):
        """Store the location of the Stage 1 database"""
        self.db_path = Path(db_path)

    def load(self, split="train"):
        """Read either training or test rows, keeping the two sets separate"""
        if split not in ("train", "test"):
            raise ValueError("Choose train or test")
        try:
            return pr.load_from_database(db_path=self.db_path, split=split)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing {self.db_path}. Run python src/database.py first") from error

    def clean(self, raw):
        """Validate the input and remove empty, unlabelled and duplicate rows"""
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")
        if raw.empty:
            raise ValueError("Empty customer table")
        pr.check_columns(raw, pr.FEATURE_COLUMNS + [pr.TARGET_COLUMN])
        labels = pd.to_numeric(raw["Churn"].dropna(), errors="raise")
        if not labels.isin([0, 1]).all():
            raise ValueError("Churn must be 0 or 1")
        clean = pr.clean_data(raw)
        if clean.empty:
            raise ValueError("No labelled customers remain")
        if (clean["Tenure"] <= 0).any():
            raise ValueError("Tenure must be positive for monthly rates")
        return clean

    def transform(self, raw):
        """Calculate monthly rates, contract duration and age group"""
        clean = self.clean(raw)
        result = pr.add_features(clean)
        assert len(result) == len(clean), "Feature creation changed the row count."
        assert result["Churn"].equals(clean["Churn"]), "Feature creation changed labels."
        return result

    def run(self, split="train"):
        """Prepare one database split without fitting a model"""
        return self.transform(self.load(split))
