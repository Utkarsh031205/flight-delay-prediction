"""
flight-delay-core: Data Preprocessing & Feature Engineering Pipeline
Module: pipeline.py
Author: Principal Machine Learning Engineer
Supported Schemas:
  - Raw U.S. DOT Bureau of Transportation Statistics (BTS) (e.g., FL_DATE, CRS_DEP_TIME, ARR_DELAY)
  - Kaggle 2015 Flight Delays format (e.g., YEAR, MONTH, DAY, SCHEDULED_DEPARTURE, ARRIVAL_DELAY)
"""

from typing import Tuple, Optional
import os
import numpy as np
import pandas as pd


# Column alias dictionary mapping alternative DOT/BTS names to canonical names
COLUMN_ALIASES = {
    # Departure time
    "CRS_DEP_TIME": "SCHEDULED_DEPARTURE",
    "CRS_DEP": "SCHEDULED_DEPARTURE",
    # Scheduled flight duration
    "CRS_ELAPSED_TIME": "SCHEDULED_TIME",
    # Target arrival delay
    "ARR_DELAY": "ARRIVAL_DELAY",
    "ARR_DELAY_NEW": "ARRIVAL_DELAY",
    # Carrier
    "OP_UNIQUE_CARRIER": "AIRLINE",
    "UNIQUE_CARRIER": "AIRLINE",
    # Flight number
    "OP_CARRIER_FL_NUM": "FLIGHT_NUMBER",
}


def load_flight_data(filepath: str = "flights.csv", nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Loads flight records from a local CSV file, automatically detecting either:
    1. BTS / DOT standard schema (FL_DATE, CRS_DEP_TIME, ARR_DELAY, CRS_ELAPSED_TIME, etc.)
    2. Kaggle 2015 schema (YEAR, MONTH, DAY, SCHEDULED_DEPARTURE, ARRIVAL_DELAY, etc.)
    """
    if os.path.exists(filepath):
        print(f"[pipeline.py] Loading raw flight records from '{filepath}'...")
        # Inspect header to load only available relevant columns
        header_sample = pd.read_csv(filepath, nrows=0)
        clean_header = {col: col.strip() for col in header_sample.columns}
        
        relevant_keywords = {
            "YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "FL_DATE", "QUARTER",
            "AIRLINE", "OP_UNIQUE_CARRIER", "UNIQUE_CARRIER", "FLIGHT_NUMBER", "OP_CARRIER_FL_NUM",
            "SCHEDULED_DEPARTURE", "CRS_DEP_TIME", "CRS_DEP",
            "SCHEDULED_TIME", "CRS_ELAPSED_TIME", "DISTANCE",
            "ARRIVAL_DELAY", "ARR_DELAY", "ARR_DEL15",
            "CANCELLED", "DIVERTED"
        }
        
        load_cols = [orig for orig, stripped in clean_header.items() if stripped.upper() in relevant_keywords]
        df = pd.read_csv(filepath, usecols=load_cols if load_cols else None, nrows=nrows, low_memory=False)
        return df

    print(f"[pipeline.py] Warning: '{filepath}' not found on local disk.")
    print("[pipeline.py] Generating a statistically calibrated synthetic flight sample for syllabus demonstration...")
    return _generate_synthetic_flights(n_samples=50000)


def _generate_synthetic_flights(n_samples: int = 50000) -> pd.DataFrame:
    """Generates synthetic flight records matching empirical DOT distributions."""
    np.random.seed(42)
    day_indices = np.random.randint(1, 365, size=n_samples)
    day_indices.sort()
    
    dates = pd.to_datetime("2015-01-01") + pd.to_timedelta(day_indices, unit="D")
    month = dates.month
    day = dates.day
    day_of_week = dates.dayofweek + 1
    
    hour = np.random.choice(np.arange(5, 24), size=n_samples, p=_departure_hour_distribution())
    minute = np.random.randint(0, 60, size=n_samples)
    scheduled_departure = hour * 100 + minute

    distance = np.random.exponential(scale=700, size=n_samples) + 150
    distance = np.clip(distance, 80, 4983)
    scheduled_time = distance / 8.0 + np.random.normal(35, 10, size=n_samples)

    is_cancelled = np.random.binomial(1, 0.015, size=n_samples)
    is_diverted = np.where(is_cancelled == 1, 0, np.random.binomial(1, 0.002, size=n_samples))

    time_factor = (hour - 5) / 19.0 * 8.0
    season_factor = np.where(np.isin(month, [6, 7, 12, 1, 2]), 6.0, 0.0)
    latent_delay = np.random.gumbel(loc=-8.0, scale=18.0, size=n_samples) + time_factor + season_factor
    
    arrival_delay = np.where(
        (is_cancelled == 1) | (is_diverted == 1),
        np.nan,
        latent_delay
    )

    airlines = np.random.choice(["WN", "DL", "AA", "UA", "B6", "OO", "EV", "NK"], size=n_samples)

    return pd.DataFrame({
        "YEAR": 2015,
        "MONTH": month,
        "DAY": day,
        "DAY_OF_WEEK": day_of_week,
        "AIRLINE": airlines,
        "FLIGHT_NUMBER": np.random.randint(100, 7000, size=n_samples),
        "SCHEDULED_DEPARTURE": scheduled_departure,
        "SCHEDULED_TIME": scheduled_time,
        "DISTANCE": distance,
        "ARRIVAL_DELAY": arrival_delay,
        "CANCELLED": is_cancelled,
        "DIVERTED": is_diverted
    })


def _departure_hour_distribution() -> np.ndarray:
    probs = np.array([
        0.04, 0.07, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06,
        0.06, 0.06, 0.06, 0.07, 0.07, 0.06, 0.05, 0.04,
        0.02, 0.01, 0.00
    ])
    return probs / probs.sum()


def preprocess_flight_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw flight records and performs principled feature engineering.
    Seamlessly adapts to both BTS standard headers and Kaggle headers.
    """
    df = raw_df.copy()

    # Normalize column names: strip whitespace and uppercase
    df.columns = [c.strip().upper() for c in df.columns]

    # Remap BTS column aliases to canonical names
    for bts_col, canon_col in COLUMN_ALIASES.items():
        if bts_col in df.columns and canon_col not in df.columns:
            df[canon_col] = df[bts_col]

    # --------------------------------------------------------------------------
    # 1. Structural Missing Data & Cancelled/Diverted Flight Filtering
    # --------------------------------------------------------------------------
    initial_count = len(df)
    completed_mask = pd.Series(True, index=df.index)

    if "CANCELLED" in df.columns:
        # Convert float/string representations to numeric (e.g. 0.00 -> 0)
        cancelled_flags = pd.to_numeric(df["CANCELLED"], errors="coerce").fillna(0)
        completed_mask &= (cancelled_flags == 0)

    if "DIVERTED" in df.columns:
        diverted_flags = pd.to_numeric(df["DIVERTED"], errors="coerce").fillna(0)
        completed_mask &= (diverted_flags == 0)

    df = df[completed_mask].copy()

    # Verify ARRIVAL_DELAY column exists
    if "ARRIVAL_DELAY" not in df.columns:
        raise KeyError(f"Could not find arrival delay column ('ARRIVAL_DELAY' or 'ARR_DELAY'). Available: {list(df.columns)}")

    # Ensure arrival delay is numeric and drop remaining NaN target records
    df["ARRIVAL_DELAY"] = pd.to_numeric(df["ARRIVAL_DELAY"], errors="coerce")
    df = df.dropna(subset=["ARRIVAL_DELAY"]).copy()
    print(f"[pipeline.py] Excluded {initial_count - len(df):,} cancelled/diverted/missing flights.")

    # --------------------------------------------------------------------------
    # 2. Binary Target Variable Engineering
    # --------------------------------------------------------------------------
    # FAA/DOT Definition: Arrival delay >= 15.0 minutes
    if "ARR_DEL15" in df.columns and df["ARR_DEL15"].notna().any():
        df["is_delayed"] = pd.to_numeric(df["ARR_DEL15"], errors="coerce").fillna(
            (df["ARRIVAL_DELAY"] >= 15.0).astype(int)
        ).astype(int)
    else:
        df["is_delayed"] = (df["ARRIVAL_DELAY"] >= 15.0).astype(int)

    delay_rate = df["is_delayed"].mean()
    print(f"[pipeline.py] Target 'is_delayed' created: {df['is_delayed'].sum():,} delayed flights (Base rate: {delay_rate:.2%}).")

    # --------------------------------------------------------------------------
    # 3. Date & DAY_OF_WEEK Extraction
    # --------------------------------------------------------------------------
    if "FL_DATE" in df.columns:
        df["DATE"] = pd.to_datetime(df["FL_DATE"], errors="coerce")
        df["DAY_OF_WEEK"] = df["DATE"].dt.dayofweek + 1  # 1=Monday ... 7=Sunday
    elif {"YEAR", "MONTH", "DAY"}.issubset(df.columns):
        df["DATE"] = pd.to_datetime({
            "year": pd.to_numeric(df["YEAR"], errors="coerce"),
            "month": pd.to_numeric(df["MONTH"], errors="coerce"),
            "day": pd.to_numeric(df["DAY"], errors="coerce")
        })
        if "DAY_OF_WEEK" not in df.columns:
            df["DAY_OF_WEEK"] = df["DATE"].dt.dayofweek + 1
    else:
        # Fallback if no full date is provided
        df["DATE"] = pd.date_range("2015-01-01", periods=len(df), freq="min")
        if "DAY_OF_WEEK" not in df.columns:
            df["DAY_OF_WEEK"] = df["DATE"].dt.dayofweek + 1

    # --------------------------------------------------------------------------
    # 4. Cyclic Time Feature Engineering
    # --------------------------------------------------------------------------
    if "SCHEDULED_DEPARTURE" not in df.columns:
        raise KeyError(f"Expected departure time ('SCHEDULED_DEPARTURE' or 'CRS_DEP_TIME'). Available: {list(df.columns)}")

    sched_dep = pd.to_numeric(df["SCHEDULED_DEPARTURE"], errors="coerce").fillna(1200).astype(int)
    dep_hour = (sched_dep // 100) % 24
    dep_min = sched_dep % 100
    minutes_from_midnight = dep_hour * 60 + dep_min
    
    total_day_minutes = 24.0 * 60.0
    radians = 2.0 * np.pi * (minutes_from_midnight / total_day_minutes)
    df["sin_dep"] = np.sin(radians)
    df["cos_dep"] = np.cos(radians)

    # --------------------------------------------------------------------------
    # 5. Continuous Features & Chronological Ordering
    # --------------------------------------------------------------------------
    if "SCHEDULED_TIME" not in df.columns:
        if "CRS_ELAPSED_TIME" in df.columns:
            df["SCHEDULED_TIME"] = pd.to_numeric(df["CRS_ELAPSED_TIME"], errors="coerce")
        else:
            df["SCHEDULED_TIME"] = 120.0  # sensible default duration

    df["SCHEDULED_TIME"] = pd.to_numeric(df["SCHEDULED_TIME"], errors="coerce")
    df["DISTANCE"] = pd.to_numeric(df["DISTANCE"], errors="coerce")

    # Impute missing operational continuous features with median
    df["SCHEDULED_TIME"] = df["SCHEDULED_TIME"].fillna(df["SCHEDULED_TIME"].median())
    df["DISTANCE"] = df["DISTANCE"].fillna(df["DISTANCE"].median())

    # Sort strictly chronologically by date and scheduled departure
    df = df.sort_values(by=["DATE", "SCHEDULED_DEPARTURE"]).reset_index(drop=True)
    print(f"[pipeline.py] Feature engineering complete. Processed dataset shape: {df.shape}.")
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts analytical feature matrix X and target series y.
    """
    feature_cols = [
        "sin_dep",
        "cos_dep",
        "DAY_OF_WEEK",
        "SCHEDULED_TIME",
        "DISTANCE"
    ]
    
    X = df[feature_cols].copy()
    y = df["is_delayed"].copy()
    return X, y
