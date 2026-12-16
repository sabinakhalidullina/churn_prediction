# Customer Churn Prediction Engine

## Project Overview

This project develops an end-to-end Customer Churn Prediction Engine using Python. Its objective is to analyse customer behaviour, identify factors associated with churn, and build machine learning models to predict whether a customer is likely to discontinue their subscription.

The project uses a Kaggle Customer Churn dataset and covers database management, data cleaning, exploratory data analysis, software architecture, unit testing, data visualization, and machine learning.

## Project Structure

- `data/` – Raw and processed datasets.
- `database/` – SQLite database.
- `src/` – Python modules for database management, data processing, and machine learning.
- `tests/` – Automated unit tests.
- `report.ipynb` – Main analytical report containing all six project stages.
- `requirements.txt` – Required Python dependencies.

## Project Stages

1. **Database Management & SQL:** Import customer data into SQLite, create related tables, and perform SQL queries.
2. **Data Wrangling & EDA:** Examine missing values, duplicates, anomalies, and data types; clean and transform the dataset.
3. **Software Architecture & OOP:** Organize reusable code into Python modules and implement the `DataProcessor` class.
4. **Defensive Programming & Testing:** Implement validation, exception handling, and automated unit tests.
5. **Data Visualization:** Explore customer behaviour and churn patterns using statistical visualizations.
6. **Machine Learning:** Build and compare classification models using Scikit-learn pipelines.

## Installation

Clone the repository and navigate to the project directory:

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place the original dataset files in the expected `data/raw/` directory.

## Running the Project

Create the SQLite database:

```bash
python -m src.database
```

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Open `report.ipynb` and run the notebook from beginning to end.

## Running Tests

From the project root, execute:

```bash
python -m pytest -q
```

## Technologies

Python, Pandas, NumPy, SQLite, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, and Pytest.
