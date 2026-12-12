"""Phase 1 - cleaning functions.

All functions here are fixed, row-by-row rules (safe before the split), except
compute_missing_rules(), which must be called on the TRAINING split only.
"""
import numpy as np
import pandas as pd

DAY_COLS = {
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}
RARE_INCOME = ["Unemployed", "Student", "Businessman", "Maternity leave"]
AMT_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
SENTINEL = 365243


def fix_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Sentinel flag + NaN, negative days -> years, placeholder and rare categories."""
    df = df.copy()
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == SENTINEL).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(SENTINEL, np.nan)
    for old, new in DAY_COLS.items():
        df[new] = -df[old] / 365
    df = df.drop(columns=list(DAY_COLS))
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)
    df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", "Not_employed")
    df["NAME_INCOME_TYPE"] = df["NAME_INCOME_TYPE"].replace(RARE_INCOME, "Other")
    return df


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    """log1p of the four money columns (leak-free fixed formula)."""
    df = df.copy()
    for c in AMT_COLS:
        df["LOG_" + c] = np.log1p(df[c])
    return df


def compute_missing_rules(train_df: pd.DataFrame, drop_above=60, flag_above=5):
    """Learn which columns to drop / flag. Call on the TRAINING split only."""
    pct = train_df.isnull().mean() * 100
    drop_cols = pct[pct > drop_above].index.tolist()
    flag_cols = [c for c in pct[(pct > flag_above) & (pct <= drop_above)].index if c != "YEARS_EMPLOYED"]
    return drop_cols, flag_cols


def apply_missing_rules(df: pd.DataFrame, drop_cols, flag_cols) -> pd.DataFrame:
    """Drop the high-missing columns and add <col>_MISSING indicator flags."""
    df = df.drop(columns=drop_cols)
    flags = pd.DataFrame({c + "_MISSING": df[c].isnull().astype(int) for c in flag_cols}, index=df.index)
    return pd.concat([df, flags], axis=1)
