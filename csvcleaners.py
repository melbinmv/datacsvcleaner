"""
Generic CSV Cleaning & Duplicate Detection Pipeline

This module provides a schema-agnostic data cleaning pipeline that:
- Infers column context (email, name, numeric, date, text, empty)
- Applies context-aware cleaning rules
- Tracks data quality changes (nulls before vs after)
- Drops fully empty columns
- Detects exact duplicates using business keys

Designed for messy, real-world CSV files.
"""

import pandas as pd
import re
from dateutil import parser
from rapidfuzz import process, fuzz


# ============================================================
# Column Type Inference
# ============================================================

def infer_column_type_v2(series: pd.Series) -> str:
    """
    Infer the semantic type of a dataframe column using
    name-based heuristics and value pattern analysis.

    Priority:
    1. Empty column
    2. Column name hints
    3. Numeric pattern detection
    4. Date pattern detection
    5. Fallback to text
    """
    column_name = str(series.name).lower()

    # Empty column check
    if is_empty_column(series):
        return "empty"

    # High-priority name-based inference
    if "email" in column_name:
        return "email"
    if any(k in column_name for k in ["date", "dob", "time"]):
        return "date"
    if any(k in column_name for k in ["name", "first", "last"]):
        return "name"

    # Sample values for pattern analysis
    sample = series.astype(str).head(20)

    # Numeric detection (handles currency symbols and commas)
    stripped = sample.str.replace(r"[$,% ]", "", regex=True)
    numeric_ratio = pd.to_numeric(stripped, errors="coerce").notnull().mean()

    if numeric_ratio > 0.5:
        return "numeric"

    # Date detection (supports multiple formats)
    date_pattern = r"(\d{4}[-/]\d{2}[-/]\d{2})|(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})"
    if sample.str.match(date_pattern).mean() > 0.5:
        return "date"

    return "text"


# ============================================================
# Empty Column Detection
# ============================================================

def is_empty_column(series: pd.Series) -> bool:
    """
    Returns True if a column contains no meaningful data.
    """
    if series.isna().all():
        return True

    non_empty = (
        series.dropna()
        .astype(str)
        .str.strip()
    )

    return non_empty.empty


# ============================================================
# Column Cleaning Functions
# ============================================================

def clean_email(series: pd.Series) -> pd.Series:
    """
    Normalize and validate email addresses.
    Invalid emails are replaced with None.
    """
    return (
        series.astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", "", regex=True)
        .where(series.str.contains(r"^[\w\.-]+@[\w\.-]+\.\w+$"), None)
    )


def clean_name(series: pd.Series) -> pd.Series:
    """
    Clean personal name fields.
    """
    return (
        series.astype(str)
        .str.title()
        .str.strip()
        .str.replace(r"[^a-zA-Z\s\-']", "", regex=True)
    )


def clean_numeric(series: pd.Series) -> pd.Series:
    """
    Convert numeric-like values to proper numbers.
    """
    return pd.to_numeric(series, errors="coerce")


def clean_date(series: pd.Series) -> pd.Series:
    """
    Parse dates using flexible date parsing.
    Invalid dates become None.
    """
    def parse_date(value):
        try:
            return parser.parse(str(value), fuzzy=True)
        except Exception:
            return None

    return series.apply(parse_date)


def clean_text(series: pd.Series) -> pd.Series:
    """
    Generic text cleaning fallback.
    """
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


# ============================================================
# Generic CSV Cleaner
# ============================================================

def clean_csv_generic(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean a dataframe by inferring column context and
    applying appropriate cleaning rules.

    Returns:
    - Cleaned DataFrame
    - Cleaning report with null counts
    """
    cleaned_df = df.copy()
    report = {}

    for column in cleaned_df.columns:
        col_type = infer_column_type_v2(cleaned_df[column])
        nulls_before = cleaned_df[column].isna().sum()

        if col_type == "email":
            cleaned_df[column] = clean_email(cleaned_df[column])
        elif col_type == "name":
            cleaned_df[column] = clean_name(cleaned_df[column])
        elif col_type == "numeric":
            cleaned_df[column] = clean_numeric(cleaned_df[column])
        elif col_type == "date":
            cleaned_df[column] = clean_date(cleaned_df[column])
        else:
            cleaned_df[column] = clean_text(cleaned_df[column])

        report[column] = {
            "inferred_type": col_type,
            "nulls_before": nulls_before,
            "nulls_after": cleaned_df[column].isna().sum()
        }

    return cleaned_df, report


# ============================================================
# Empty Column Removal
# ============================================================

def drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns that contain no meaningful data.
    """
    return df.loc[:, ~df.apply(is_empty_column)]
# ============================================================
# Duplicates Removal
# ============================================================

def inspect_duplicates(df: pd.DataFrame, subset: list = None):
    """
    Combine duplicate detection and conflict highlighting.

    This function:
    - Identifies duplicate rows based on business keys (subset)
    - Groups duplicate records together
    - Highlights columns with conflicting values
    - Adds a 'Conflicts' column describing mismatched fields

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe to inspect.

    subset : list, optional
        Columns used as business keys.
        If None, full-row duplicates are inspected.

    Returns
    -------
    pd.DataFrame
        DataFrame containing duplicate rows with a 'Conflicts' column.
    """

    # ------------------------------------------------------------
    # 1. Identify all rows that belong to a duplicate group
    # ------------------------------------------------------------
    is_duplicate = df.duplicated(subset=subset, keep=False)

    if not is_duplicate.any():
        print("No duplicates found.")
        return pd.DataFrame(columns=df.columns)

    # ------------------------------------------------------------
    # 2. Filter and sort duplicates for readability
    # ------------------------------------------------------------
    sort_cols = subset if subset else list(df.columns)
    dupes = (
        df[is_duplicate]
        .copy()
        .sort_values(by=sort_cols)
    )

    # ------------------------------------------------------------
    # 3. Internal logic to find conflicting columns within each group
    # ------------------------------------------------------------
    def find_diffs(group):
        diff_cols = [
            col for col in group.columns
            if group[col].nunique() > 1
        ]

        group["Conflicts"] = (
            ", ".join(diff_cols)
            if diff_cols
            else "Perfect Match"
        )
        return group

    # ------------------------------------------------------------
    # 4. Group duplicates and apply conflict logic
    # ------------------------------------------------------------
    group_by_cols = subset if subset else list(df.columns)

    highlighted_view = (
        dupes
        .groupby(group_by_cols, group_keys=False, dropna=False)
        .apply(find_diffs)
    )

    return highlighted_view
# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    df = pd.read_csv("messy_data_20.csv")

    # Drop fully empty columns
    df = drop_empty_columns(df)

    # Clean dataset
    cleaned_df, cleaning_report = clean_csv_generic(df)

    # Save cleaned data
    cleaned_df.to_csv("cleaned_data.csv", index=False)

    # Print cleaning report
    print("\nCLEANING REPORT:")
    for col, info in cleaning_report.items():
        print(f"{col}: {info}")

    # Print Duplicates
    df_duplicates = inspect_duplicates(cleaned_df, subset=["User_Email"])
    print(df_duplicates)

    # Drop Duplicates 
    # Standardize
    cleaned_df['User_Email'] = cleaned_df['User_Email'].str.lower()

    # Drop the duplicates
    # keep='first' keeps the original entry and removes the 'copies'
    df_final = cleaned_df.drop_duplicates(subset=['User_Email'], keep='first')

    # 3. View the final unique rows
    print(f"Rows before: {len(cleaned_df)}")
    print(f"Rows after: {len(df_final)}")
    print(df_final)
