import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from typing import List
from sklearn.decomposition import KernelPCA
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


def _ensure_time_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "utc_hour" not in df.columns or "weekday" not in df.columns:
        ts = df["withdrawal_init_timestamp"].astype("int64")
        if ts.max() > 10**12:
            ts = ts // 1000
        dt = pd.to_datetime(ts, unit="s", utc=True)
        df["utc_hour"] = dt.dt.hour.astype(int)
        df["weekday"] = dt.dt.weekday.astype(int)
    return df


def _prepare_gas_prev(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "gas_prev" not in df.columns:
        df["gas_prev"] = df["effective_gas_price_wei"]
    else:
        df["gas_prev"] = df["gas_prev"].fillna(df.get("effective_gas_price_wei"))
    return df


def _ensure_timestamp_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "timestamp" not in df.columns:
        ts = df["withdrawal_init_timestamp"].astype("int64")
        if ts.max() > 10**12:
            ts = ts // 1000
        df["timestamp"] = ts.astype("int64")
    return df


def _normalize_amount_columns(labeled: pd.DataFrame, unlabeled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labeled = labeled.copy()
    unlabeled = unlabeled.copy()
    if "user_amount_eth" not in labeled.columns and "amount" in labeled.columns:
        labeled["user_amount_eth"] = labeled["amount"]
    if "user_amount_eth" not in unlabeled.columns and "amount" in unlabeled.columns:
        unlabeled["user_amount_eth"] = unlabeled["amount"]
    return labeled, unlabeled


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labeled", required=True)
    parser.add_argument("--unlabeled", required=True)
    parser.add_argument("--target-col", default="user_fee_eth")
    parser.add_argument("--group-col", default=None)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    labeled = pd.read_csv(args.labeled)
    unlabeled = pd.read_csv(args.unlabeled)

    labeled = _ensure_timestamp_col(_prepare_gas_prev(_ensure_time_cols(labeled)))
    unlabeled = _ensure_timestamp_col(_prepare_gas_prev(_ensure_time_cols(unlabeled)))
    labeled, unlabeled = _normalize_amount_columns(labeled, unlabeled)

    feature_cols = [
        "timestamp",
        "utc_hour",
        "weekday",
        "effective_gas_price_wei",
    ]
    X = labeled[feature_cols].astype(float)
    y = labeled[args.target_col].astype(float)
    payout_count = labeled["payout_count"].astype(float)
    mask = y.notna() & payout_count.notna()
    X = X[mask]
    y = (y * payout_count)[mask]
    U = unlabeled[feature_cols].astype(float)

    scaler = StandardScaler().fit(U)
    U_scaled = scaler.transform(U)

    rng = np.random.RandomState(0)
    subset_size = min(4000, U_scaled.shape[0])
    subset_idx = rng.choice(U_scaled.shape[0], size=subset_size, replace=False)

    if args.group_col and args.group_col in labeled.columns:
        cv = GroupKFold(n_splits=5)
        groups = labeled.loc[mask, args.group_col]
    else:
        cv = KFold(n_splits=5, shuffle=True, random_state=0)
        groups = None

    candidates = [2, 3, 5]
    best = {"score": float("inf")}
    models = []
    for n_components in candidates:
        kpca = KernelPCA(n_components=n_components, kernel="rbf").fit(
            U_scaled[subset_idx]
        )
        X_trans = kpca.transform(scaler.transform(X))

        for max_depth in [3, 5, 7]:
            for learning_rate in [0.05, 0.1]:
                for max_iter in [200, 400]:
                    model = HistGradientBoostingRegressor(
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        max_iter=max_iter,
                        random_state=0,
                    )
                    scores = -cross_val_score(
                        model,
                        X_trans,
                        y,
                        cv=cv,
                        scoring="neg_mean_squared_error",
                        groups=groups,
                    )
                    mean_mse = float(np.mean(scores))
                    if mean_mse < best["score"]:
                        best = {
                            "score": mean_mse,
                            "model": "hgb",
                            "n_components": n_components,
                            "max_depth": max_depth,
                            "learning_rate": learning_rate,
                            "max_iter": max_iter,
                        }

    kpca = KernelPCA(n_components=best["n_components"], kernel="rbf").fit(
        U_scaled[subset_idx]
    )
    X_trans = kpca.transform(scaler.transform(X))

    model = HistGradientBoostingRegressor(
        max_depth=best.get("max_depth", 5),
        learning_rate=best.get("learning_rate", 0.1),
        max_iter=best.get("max_iter", 200),
        random_state=0,
    )

    model.fit(X_trans, y)

    payout_model = None
    payout_features = feature_cols
    if all(c in unlabeled.columns for c in payout_features) and "payout_count" in unlabeled.columns:
        payout_X = unlabeled[payout_features].astype(float)
        payout_y = unlabeled["payout_count"].astype(float)
        payout_model = RandomForestRegressor(
            n_estimators=300,
            random_state=0,
            n_jobs=-1,
        )
        payout_model.fit(payout_X, payout_y)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "semi_supervised_metrics.json"), "w") as f:
        json.dump(best, f, indent=2)

    joblib.dump(
        {
            "scaler": scaler,
            "kpca": kpca,
            "model": model,
            "feature_cols": feature_cols,
            "target_col": args.target_col,
            "payout_model": payout_model,
            "batch_target": True,
            "payout_features": payout_features,
        },
        os.path.join(args.outdir, "semi_supervised_model.joblib"),
    )

    print(f"MSE: {best['score']:.6e}")
    print(f"best_model={best['model']}")
    print(f"best_n_components={best['n_components']}")
