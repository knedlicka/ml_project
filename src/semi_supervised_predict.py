import argparse
import joblib
import pandas as pd
import requests

from .config import CONFIG


def _etherscan_gas_price_wei() -> float:
    params = {
        "module": "proxy",
        "action": "eth_gasPrice",
        "chainid": str(CONFIG.chain_id),
        "apikey": CONFIG.etherscan_api_key,
    }
    resp = requests.get(CONFIG.etherscan_api_url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    result = data.get("result")
    if not result:
        raise RuntimeError(f"Etherscan gas price error: {data}")
    return int(result, 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--timestamp", type=int, required=True)
    args = parser.parse_args()

    artifacts = joblib.load(f"{args.models}/semi_supervised_model.joblib")
    scaler = artifacts["scaler"]
    kpca = artifacts["kpca"]
    model = artifacts["model"]
    target_col = artifacts.get("target_col", "network_fee_eth")
    payout_model = artifacts.get("payout_model")
    payout_features = artifacts.get("payout_features", [])
    batch_target = bool(artifacts.get("batch_target", False))

    feature_cols = artifacts.get("feature_cols", [])

    ts = pd.to_datetime(args.timestamp, unit="s", utc=True)
    hour = int(ts.hour)
    weekday = int(ts.weekday())

    base_features = {
        "timestamp": args.timestamp,
        "utc_hour": hour,
        "weekday": weekday,
    }
    effective_gas_price_wei = None
    if "effective_gas_price_wei" in feature_cols:
        effective_gas_price_wei = float(_etherscan_gas_price_wei())
        base_features["effective_gas_price_wei"] = effective_gas_price_wei
    payout_count = None
    payout_source = None
    if batch_target:
        if payout_model is not None:
            payout_row = {**base_features}
            payout_X = pd.DataFrame(
                [[payout_row[c] for c in payout_features]],
                columns=payout_features,
            ).astype(float)
            payout_pred = float(payout_model.predict(payout_X)[0])
            payout_count = int(round(payout_pred))
            payout_count = min(50, max(1, payout_count))
            payout_source = "predicted"
        else:
            raise RuntimeError("Missing payout_model for payout_count")
    if not feature_cols:
        feature_cols = list(base_features.keys())
    extra_cols = [c for c in feature_cols if c not in base_features]
    if extra_cols:
        raise RuntimeError(f"Unsupported features in model for CLI: {extra_cols}")

    row = {**base_features}
    X = pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols).astype(float)
    X_scaled = scaler.transform(X)
    X_trans = kpca.transform(X_scaled)
    pred_batch_fee = float(model.predict(X_trans)[0])
    pred_fee = pred_batch_fee
    if batch_target and payout_count:
        pred_fee = pred_batch_fee / payout_count

    resp = requests.get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={"ids": "ethereum", "vs_currencies": "eur"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    eth_eur = data.get("ethereum", {}).get("eur")
    if eth_eur is None:
        raise RuntimeError(f"ETH/EUR rate error: {data}")
    pred_fee_eur = pred_fee * float(eth_eur)

    if target_col == "network_fee_eur":
        if batch_target:
            print(f"predicted_batch_fee_eur={pred_batch_fee:.4f}")
        print(f"predicted_user_fee_eur={pred_fee:.4f}")
        print(f"eth_eur_rate={float(eth_eur):.2f}")
        print(f"predicted_user_fee_eth={pred_fee / float(eth_eur):.10f}")
    else:
        if batch_target:
            print(f"predicted_batch_fee_eth={pred_batch_fee:.10f}")
        print(f"predicted_user_fee_eth={pred_fee:.10f}")
        print(f"predicted_user_fee_eur={pred_fee_eur:.4f}")
        print(f"eth_eur_rate={float(eth_eur):.2f}")
    if effective_gas_price_wei is not None:
        print(f"used_effective_gas_price_wei={effective_gas_price_wei:.2f}")
    if payout_count is not None:
        if payout_source == "predicted":
            print(f"predicted_payout_count={payout_count}")
        else:
            print(f"used_payout_count={payout_count}")
