import argparse
import json
from typing import Dict, List

import requests

from .config import CONFIG


FROM_ADDRESS = "0x0000000000000000000000000000000000000000"
NONCE = 0
METHOD_SELECTOR = "0x1a1da075"  # Coinbase batch method
GAS_LIMIT = 2_000_000


def _etherscan_get(params: Dict[str, str]) -> Dict:
    if not CONFIG.etherscan_api_key:
        raise RuntimeError("Missing ETHERSCAN_API_KEY env var")
    params = {
        **params,
        "apikey": CONFIG.etherscan_api_key,
        "chainid": str(CONFIG.chain_id),
    }
    resp = requests.get(CONFIG.etherscan_api_url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "status" in data and data.get("status") not in ("1", 1):
        raise RuntimeError(f"Etherscan error: {data}")
    return data


def _gas_price_wei() -> int:
    data = _etherscan_get({"module": "proxy", "action": "eth_gasPrice"})
    return int(data["result"], 16)


def _pad32(hex_no_prefix: str) -> str:
    return hex_no_prefix.rjust(64, "0")


def _encode_address(addr: str) -> str:
    return _pad32(addr.lower().replace("0x", ""))


def _encode_uint256(value: int) -> str:
    return _pad32(hex(value)[2:])


def _encode_address_array(addrs: List[str]) -> str:
    out = _encode_uint256(len(addrs))
    for a in addrs:
        out += _encode_address(a)
    return out


def _encode_uint256_array(values: List[int]) -> str:
    out = _encode_uint256(len(values))
    for v in values:
        out += _encode_uint256(v)
    return out


def _build_calldata(addrs: List[str], values: List[int]) -> str:
    n = len(addrs)
    offset_addrs = 0x40
    offset_vals = 0x40 + 32 + 32 * n
    head = _encode_uint256(offset_addrs) + _encode_uint256(offset_vals)
    body = _encode_address_array(addrs) + _encode_uint256_array(values)
    return METHOD_SELECTOR + head + body


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--payout-count", type=int, required=True)
    parser.add_argument("--amount-wei", type=int, default=10**15)
    args = parser.parse_args()

    # Dummy recipients for sizing
    addrs = [
        f"0x00000000000000000000000000000000000000{(i+1):02x}"
        for i in range(args.payout_count)
    ]
    values = [args.amount_wei] * args.payout_count

    gas_price = _gas_price_wei()
    data = _build_calldata(addrs, values)

    tx = {
        "from": FROM_ADDRESS,
        "to": CONFIG.coinbase_batch_address,
        "nonce": NONCE,
        "gas": GAS_LIMIT,
        "gasPrice": gas_price,
        "value": 0,
        "data": data,
        "chainId": CONFIG.chain_id,
    }

    print(json.dumps(tx, indent=2))
