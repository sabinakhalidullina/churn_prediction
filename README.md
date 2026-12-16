# Customer Churn Prediction Engine

Final project for the course Programming for Data Science (Python).
Topic 4: Customer Churn Prediction Engine. Group 6.

## Team

| Name | Stages |
|---|---|
| Sabina Khalidullina | Stage 1 (database and SQL), Stage 6 (machine learning) |
| Akhmed Omarov | Stage 2 (data cleaning and EDA), Stage 5 (visualisation) |
| Yasmina Nuruzova | Stage 3 (OOP and project structure), Stage 4 (tests) |

## What is this project about

Churn is when a customer stops using a service and cancels the subscription. For a company it is cheaper to keep a customer than to find a new one, so it is useful to know in advance who is going to leave.

In this project we try to understand which customers leave and why, and then we build a model that predicts if a customer will churn.

## Data

We used the Customer Churn Dataset from Kaggle:
https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset

It has two files:

- `churn_train.csv` - 440,833 customers
- `churn_test.csv` - 64,374 customers

For every customer there is Age, Gender, Tenure, Usage Frequency, Support Calls, Payment Delay, Subscription Type, Contract Length, Total Spend, Last Interaction and the target column Churn (1 = the customer left, 0 = the customer stayed).

The original files from Kaggle are called `customer_churn_dataset-training-master.csv` and `customer_churn_dataset-testing-master.csv`. We renamed them to `churn_train.csv` and `churn_test.csv` and put them in `data/raw/`.

## Research questions

1. **RQ1.** How are tenure, usage frequency and the last interaction connected to churn?
2. **RQ2.** Do support calls and payment delays show which customers are more likely to leave?
3. **RQ3.** How are subscription type, contract length and total spend connected to churn?
4. **RQ4.** How well can we predict churn with machine learning, and which features matter the most?

RQ1-RQ3 are answered with SQL queries (Stage 1) and plots (Stage 5). RQ4 is answered in Stage 6.

## Project structure

```
programming_final/
├── data/
│   ├── raw/                  # original csv files
│   └── processed/            # csv files made by database.py (created when you run it)
├── database/                 # churn.db, created by database.py
├── notebooks/
│   ├── stage2_stage5_eda.ipynb
│   └── stage3_stage4.ipynb
├── src/
│   ├── __init__.py
│   ├── database.py           # Stage 1: creates the SQLite database and runs SQL queries
│   ├── processing.py         # Stage 2: cleaning functions and new features
│   ├── data_processor.py     # Stage 3: DataProcessor class
│   └── ml.py                 # Stage 6: models and evaluation
├── tests/
│   └── test_processing.py    # Stage 4: unit tests
├── report.ipynb              # main report with all 6 stages
├── report.html               # the same report, already run
├── requirements.txt
└── README.md
```

## How to run the project

1. Clone the repository:

```bash
git clone https://github.com/sabinakhalidullina/programming_final.git
cd programming_final
```

2. Install the libraries (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

3. Check that `churn_train.csv` and `churn_test.csv` are in `data/raw/`. If not, download them from Kaggle and rename them like above.

4. Create the database:

```bash
python -m src.database
```

At the end it should print `Stage 1 completed successfully.`

5. Open Jupyter from the project folder and run `report.ipynb` with Restart & Run All:

```bash
jupyter notebook
```

If you just want to see the results without running anything, open `report.html` in a browser.

## Tests

From the project folder run:

```bash
python -m pytest -q
```

There are 14 tests and all of them pass.

## What we did in each stage

**Stage 1 - Database and SQL.** We load both csv files into a SQLite database with two tables: `Customer_Profile` (age, gender, train or test) and `Customer_Behavior` (tenure, calls, payments, subscription, churn). They are connected by `record_id` (primary key and foreign key). Then we wrote SQL queries with JOIN, WHERE and GROUP BY for RQ1, RQ2 and RQ3.

**Stage 2 - Data cleaning and EDA.** We checked data types, missing values, duplicates and outliers (IQR rule). We found only one completely empty row and removed it. There were no duplicates and no outliers. We also fixed the data types and made 4 new features: `spend_per_month`, `calls_per_month`, `contract_months` and `age_group`. For reshaping we used groupby, pivot_table and melt.

**Stage 3 - OOP and structure.** All the code is in `.py` files in `src/`, the notebooks only call the functions. The `DataProcessor` class loads one split (train or test), cleans it and adds the features. All functions and classes have docstrings.

**Stage 4 - Defensive programming and tests.** We used try/except for missing files and database errors and assert to check the data after cleaning. The pytest tests check the cleaning and the new features, and also that bad input (missing column, empty table, wrong Churn values) gives a clear error.

**Stage 5 - Visualisation.** We made 5 plots of different types: line plot, histogram, boxplots, bar chart and a correlation heatmap. Every plot has a title, axis labels and a short interpretation in the report.

**Stage 6 - Machine learning.** We kept the original train and test files separate. Scaling and one-hot encoding are done inside a scikit-learn `Pipeline` with `ColumnTransformer`, so there is no data leakage. We compared a baseline (DummyClassifier), Logistic Regression and Random Forest with 5-fold cross-validation and then checked them on the test file.

## Main results

- **Support calls** are the strongest sign of churn: every customer with 6 or more calls left.
- **Monthly contract**: 100% of these customers left. On quarterly and annual contracts it is about 46%. The subscription type (Basic, Standard, Premium) almost does not matter.
- Customers who left are older (median 42 vs 37), pay later (15 vs 10 days delay) and spend less (534 vs 750).
- Engagement matters less: more than 15 days without activity gives 67% churn vs 49%, and tenure has no clear effect.
- **Models:** in cross-validation on the train file Random Forest was almost perfect (ROC-AUC 1.000, F1 0.999). But on the test file the results were much lower: Logistic Regression had the best ROC-AUC (0.657) and F1 (0.676), Random Forest had ROC-AUC 0.581.

## Limitations

- The data looks partly synthetic. Some groups have exactly 100% churn (monthly contract, age over 50, 6+ support calls), which is very unusual for real customers.
- The test file is different from the train file. For example churn is 57% in train and 47% in test, and the strong rules from train do not work the same way in test. Because of this the models do very well in cross-validation but much worse on the test set.

## Libraries

numpy, pandas, scikit-learn, matplotlib, seaborn, jupyter, pytest. The database uses `sqlite3`, which comes with Python.
