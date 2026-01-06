import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def _ensure_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "utc_hour" not in df.columns or "weekday" not in df.columns:
        ts = df["withdrawal_init_timestamp"].astype("int64")
        dt = pd.to_datetime(ts, unit="s", utc=True)
        df["utc_hour"] = dt.dt.hour.astype(int)
        df["weekday"] = dt.dt.weekday.astype(int)
    return df


def _ensure_timestamp_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "timestamp" not in df.columns:
        ts = df["withdrawal_init_timestamp"].astype("int64")
        df["timestamp"] = ts.astype("int64")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled", required=True)
    parser.add_argument("--unlabeled", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    labeled = pd.read_csv(args.labeled)
    labeled = _ensure_timestamp_col(_ensure_time_cols(labeled))
    unlabeled = pd.read_csv(args.unlabeled)
    unlabeled = _ensure_timestamp_col(_ensure_time_cols(unlabeled))

    feature_cols = ["timestamp", "utc_hour", "weekday", "effective_gas_price_wei"]

    payout_model = RandomForestRegressor(
        n_estimators=300,
        random_state=0,
        n_jobs=-1,
    )
    payout_model.fit(
        labeled[feature_cols].astype(float),
        labeled["payout_count"].astype(float),
    )

    gas_price_model = RandomForestRegressor(
        n_estimators=300,
        random_state=0,
        n_jobs=-1,
    )
    gas_train = unlabeled
    gas_price_model.fit(
        gas_train[["timestamp", "utc_hour", "weekday"]].astype(float),
        gas_train["effective_gas_price_wei"].astype(float),
    )

    gas_used_base = None
    gas_used_per_payout = None
    if "gas_used" in unlabeled.columns and "payout_count" in unlabeled.columns:
        uc = unlabeled[["gas_used", "payout_count"]].dropna()
        uc = uc[uc["payout_count"] > 0]
        if not uc.empty:
            per_payout = (uc["gas_used"] / uc["payout_count"]).median()
            base = (uc["gas_used"] - per_payout * uc["payout_count"]).median()
            gas_used_per_payout = float(per_payout)
            gas_used_base = float(max(21000.0, base))  # 21000 is a standard tx gas on eth (no smart-contract)

    os.makedirs(args.outdir, exist_ok=True)
    joblib.dump(
        {
            "feature_cols": feature_cols,
            "payout_model": payout_model,
            "payout_features": feature_cols,
            "gas_price_model": gas_price_model,
            "gas_price_features": ["timestamp", "utc_hour", "weekday"],
            "gas_used_base": gas_used_base,
            "gas_used_per_payout": gas_used_per_payout,
        },
        os.path.join(args.outdir, "supervised_model.joblib"),
    )
