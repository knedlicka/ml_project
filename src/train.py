import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV

from .features import build_feature_matrix, add_time_features


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df = df.dropna()

    X, y = build_feature_matrix(df)

    groups = df["tx_hash"]
    cv = GroupKFold(n_splits=5)
    param_grid = {
        "n_estimators": [200, 500],
        "max_depth": [None, 8, 16],
        "min_samples_leaf": [1, 3, 5],
    }
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X, y, groups=groups)
    mse_mean = float(-grid.best_score_)
    mse_std = float(np.std(grid.cv_results_["mean_test_score"]))
    fee_model = grid.best_estimator_

    df_time = add_time_features(df)
    X_base = df_time[["hour", "weekday"]]
    y_base = df_time["effective_gas_price_wei"].astype(float)
    base_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )
    base_model.fit(X_base, y_base)

    os.makedirs(args.outdir, exist_ok=True)
    joblib.dump(fee_model, os.path.join(args.outdir, "fee_model.joblib"))
    joblib.dump(base_model, os.path.join(args.outdir, "base_fee_model.joblib"))

    meta = {
        "mse_cv_mean": mse_mean,
        "mse_cv_std": mse_std,
        "cv_folds": 5,
        "cv_type": "GroupKFold",
        "group_col": "tx_hash",
        "best_params": grid.best_params_,
    }
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"MSE: {mse_mean:.6e}")
