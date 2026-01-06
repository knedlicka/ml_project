import argparse

import joblib
import pandas as pd
import requests

from .config import CONFIG

from .features import build_feature_matrix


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
    return int(result, 16)


def _eth_eur_rate() -> float:
    resp = requests.get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={"ids": "ethereum", "vs_currencies": "eur"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    rate = data.get("ethereum", {}).get("eur")
    return float(rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", type=int, required=True)
    args = parser.parse_args()

    fee_model = joblib.load("models/fee_model.joblib")
    base_model = joblib.load("models/base_fee_model.joblib")

    ts = pd.to_datetime(args.timestamp, unit="s", utc=True)
    hour = int(ts.hour)
    weekday = int(ts.weekday())

    base_X = pd.DataFrame({"hour": [hour], "weekday": [weekday]})
    gas_at_timestamp = float(base_model.predict(base_X)[0])
    if not CONFIG.etherscan_api_key:
        gas_prev = gas_at_timestamp
    else:
        gas_prev = float(_etherscan_gas_price_wei())

    df = pd.DataFrame(
        {
            "timestamp": [args.timestamp or 0],
            "effective_gas_price_wei": [gas_prev],
            "gas_prev": [gas_prev],
            "hour": [hour],
            "weekday": [weekday],
            "user_fee_eth": [0.0],
        }
    )

    X, _ = build_feature_matrix(df)
    pred_fee = float(fee_model.predict(X)[0])
    gas_for_normal = gas_prev
    normal_transfer_fee_eth = (gas_for_normal * 21000) / 1e18

    eth_eur = _eth_eur_rate()
    pred_fee_eur = pred_fee * eth_eur
    normal_transfer_fee_eur = normal_transfer_fee_eth * eth_eur

    print(f"predicted_user_fee_eur={pred_fee_eur:.4f}")
    print(f"normal_transfer_fee_eur={normal_transfer_fee_eur:.4f}")
