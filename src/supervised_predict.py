import argparse

import joblib
import pandas as pd
import requests

from .config import CONFIG


# Hardcoded defaults for batch tx simulation
CHAIN_ID = 1
FROM_ADDRESS = "0x0000000000000000000000000000000000000000"
NONCE = 0
METHOD_SELECTOR = "0x1a1da075"
GAS_LIMIT = 2_000_000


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--timestamp", type=int, required=True)
    args = parser.parse_args()

    artifacts = joblib.load(f"{args.models}/supervised_model.joblib")
    payout_model = artifacts.get("payout_model")
    payout_features = artifacts.get("payout_features", [])
    gas_price_model = artifacts.get("gas_price_model")
    gas_price_features = artifacts.get("gas_price_features", [])
    gas_used_base = artifacts.get("gas_used_base")
    gas_used_per_payout = artifacts.get("gas_used_per_payout")

    ts = pd.to_datetime(args.timestamp, unit="s", utc=True)
    hour = int(ts.hour)
    weekday = int(ts.weekday())

    if gas_price_model is not None and gas_price_features:
        gas_row = {
            "timestamp": args.timestamp,
            "utc_hour": hour,
            "weekday": weekday,
        }
        gas_X = pd.DataFrame(
            [[gas_row[c] for c in gas_price_features]], columns=gas_price_features
        ).astype(float)
        effective_gas_price_wei = float(gas_price_model.predict(gas_X)[0])
    else:
        if not CONFIG.etherscan_api_key:
            raise RuntimeError("Missing ETHERSCAN_API_KEY for Etherscan gas price")
        effective_gas_price_wei = float(_etherscan_gas_price_wei()) * 2  # Coinbase overpays by this much to get instant txs

    payout_count = None
    if payout_model is not None and payout_features:
        payout_row = {
            "timestamp": args.timestamp,
            "utc_hour": hour,
            "weekday": weekday,
            "effective_gas_price_wei": effective_gas_price_wei,
        }
        payout_X = pd.DataFrame(
            [[payout_row[c] for c in payout_features]], columns=payout_features
        ).astype(float)
        payout_pred = float(payout_model.predict(payout_X)[0])
        payout_count = int(round(payout_pred))
        payout_count = min(50, max(1, payout_count))
    else:
        raise RuntimeError("Missing payout_count and payout_model")

    resp = requests.get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={"ids": "ethereum", "vs_currencies": "eur"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    eth_eur = data.get("ethereum", {}).get("eur")

    gas_used_est = GAS_LIMIT
    if gas_used_base is not None and gas_used_per_payout is not None:
        gas_used_est = gas_used_base + gas_used_per_payout * payout_count
    expected_batch_fee_eth = (effective_gas_price_wei * gas_used_est) / 1e18
    predicted_user_fee_eth = expected_batch_fee_eth / payout_count
    predicted_user_fee_eur = predicted_user_fee_eth * float(eth_eur)

    print(f"predicted_user_fee_eur={predicted_user_fee_eur:.4f}")

    print(f"used_effective_gas_price_gwei={effective_gas_price_wei / 1e9:.6f}")
    print(f"expected_batch_tx_fee_eur={expected_batch_fee_eth * float(eth_eur):.4f}")
    print(f"predicted_payout_count={payout_count}")
