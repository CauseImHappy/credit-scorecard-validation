"""Cleaning rules and the train/test split, shared by all notebooks."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "SeriousDlqin2yrs"
UTIL = "RevolvingUtilizationOfUnsecuredLines"
PAST_DUE = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
SPECIAL_CODES = [96, 98]  # not real counts; the same 269 rows carry them in all three columns


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules found in 01_eda. Missing values are kept as NaN
    so that WoE binning gives them their own bin."""
    df = df.copy()
    # 1. Impossible age: drop borrowers under 18 (one row with age 0).
    df = df[df["age"] >= 18]
    # 2. Past-due codes 96/98 are placeholders, not counts. Mark as missing,
    #    so they get their own bin instead of looking like "98 late payments".
    for c in PAST_DUE:
        df.loc[df[c].isin(SPECIAL_CODES), c] = np.nan
    # 3. Utilisation above 10x the credit limit is almost certainly a data error.
    df.loc[df[UTIL] > 10, UTIL] = np.nan
    return df.reset_index(drop=True)


def load_split(path="../data/cs-training.csv", test_size=0.3, seed=42):
    """Load, clean and split 70/30, keeping the default rate equal in both parts."""
    df = clean(pd.read_csv(path))
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
