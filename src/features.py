from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "utc_hour" in df.columns and "weekday" in df.columns:
        df["hour"] = df["utc_hour"].astype(int)
        df["weekday"] = df["weekday"].astype(int)
        return df

    ts = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["hour"] = ts.dt.hour.astype(int)
    df["weekday"] = ts.dt.weekday.astype(int)
    return df


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = add_time_features(df)

    gas_prev = df.get("gas_prev")
    if gas_prev is None:
        gas_prev = df["effective_gas_price_wei"]
    else:
        gas_prev = gas_prev.fillna(df["effective_gas_price_wei"])
    df["log_gas_prev"] = np.log(gas_prev + 1)

    X = df[
        [
            "log_gas_prev",
            "hour",
            "weekday",
        ]
    ]
    y = df["user_fee_eth"]
    return X, y


def build_base_fee_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_time_features(df)
    X = df[["hour", "weekday"]].copy()
    X["log_effective_gas"] = np.log(df["effective_gas_price_wei"] + 1)
    return X
