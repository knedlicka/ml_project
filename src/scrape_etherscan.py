import argparse
import csv
import time
import random
from datetime import datetime, timezone
from typing import Dict, Iterable, List

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import CONFIG


REQUEST_TIMEOUT = 60.0
RATE_SLEEP = 1.0
MAX_RETRIES = 5
MIN_UNIQUE_PAYOUTS = 2
START_BLOCK = 0
END_BLOCK = 99999999


def _build_session(retries: int) -> requests.Session:
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        status=retries,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _etherscan_get(
    params: Dict[str, str],
    max_retries: int | None = None,
    rate_sleep: float | None = None,
) -> Dict:
    if max_retries is None:
        max_retries = MAX_RETRIES
    if rate_sleep is None:
        rate_sleep = RATE_SLEEP
    params = {
        **params,
        "apikey": CONFIG.etherscan_api_key,
        "chainid": str(CONFIG.chain_id),
    }
    for attempt in range(1, max_retries + 1):
        resp = SESSION.get(CONFIG.etherscan_api_url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if "status" in data and data.get("status") not in ("1", 1):
            message = str(data.get("message", ""))
            result = str(data.get("result", ""))
            if "No transactions found" in message:
                return {"result": []}
            if "rate limit" in result.lower():
                time.sleep(rate_sleep * attempt)
                continue
            if "timeout" in message.lower() or "server too busy" in message.lower():
                time.sleep(rate_sleep * attempt)
                continue
            raise RuntimeError(f"Etherscan error: {data}")
        return data
    raise RuntimeError("Etherscan error: rate limit retries exceeded")


def _txlist(
    address: str,
    start_block: int,
    end_block: int,
    sort: str,
    page: int = 1,
    offset: int = 100,
) -> List[Dict]:
    params = {
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": str(start_block),
        "endblock": str(end_block),
        "sort": sort,
        "page": str(page),
        "offset": str(offset),
    }
    data = _etherscan_get(params)
    return data.get("result", [])

def _latest_block() -> int:
    data = _etherscan_get({"module": "proxy", "action": "eth_blockNumber"})
    return int(data.get("result", "0x0"), 16)

def _tx_receipt(tx_hash: str) -> Dict:
    params = {
        "module": "proxy",
        "action": "eth_getTransactionReceipt",
        "txhash": tx_hash,
    }
    data = _etherscan_get(params)
    return data.get("result", {})

def _txlist_internal(tx_hash: str) -> List[Dict]:
    params = {
        "module": "account",
        "action": "txlistinternal",
        "txhash": tx_hash,
    }
    data = _etherscan_get(params)
    return data.get("result", [])


def iter_coinbase_batch_txs(
    address: str,
    start_block: int,
    end_block: int,
    sort: str,
    page: int = 1,
    offset: int = 100,
) -> Iterable[Dict]:
    txs = _txlist(address, start_block, end_block, sort, page=page, offset=offset)
    for tx in txs:
        # Skip failed txs
        if tx.get("isError") == "1":
            continue
        yield tx


def to_eth(value) -> float:
    if isinstance(value, str):
        wei = int(value, 16) if value.startswith("0x") else int(value)
    else:
        wei = int(value)
    return wei / 1e18


def to_int(value: str) -> int:
    return int(value, 16) if isinstance(value, str) and value.startswith("0x") else int(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-txs", type=int, default=300)
    parser.add_argument("--min-txs", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=100)
    args = parser.parse_args()

    global SESSION
    SESSION = _build_session(MAX_RETRIES)

    fieldnames = [
        "tx_hash",
        "timestamp",
        "utc_hour",
        "weekday",
        "user_amount_eth",
        "batch_total_eth",
        "payout_count",
        "effective_gas_price_wei",
        "gas_prev",
        "gas_used",
        "user_fee_eth",
    ]

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        target = 0
        if args.max_txs:
            target = args.max_txs + 1
        elif args.min_txs:
            target = args.min_txs
        if target <= 0:
            raise RuntimeError("Provide --max-txs or --min-txs")

        current_end = END_BLOCK
        if current_end >= 99999999:
            latest = _latest_block()
            if latest:
                current_end = latest
        current_start = START_BLOCK
        rng = random.Random(0)
        txs = []
        blocks_scanned = 0
        while current_end >= current_start and len(txs) < target:
            page_txs = _txlist(
                CONFIG.coinbase_batch_address,
                current_end,
                current_end,
                "asc",
                page=1,
                offset=args.page_size,
            )
            blocks_scanned += 1
            page_txs = [tx for tx in page_txs if tx.get("isError") != "1"]
            if page_txs:
                txs.append(rng.choice(page_txs))
            current_end -= 500

        # Ensure gas_prev is based on chronological order.
        txs = sorted(txs, key=lambda t: int(t.get("timeStamp", 0)))

        drop_first = len(txs) >= 2

        written = 0
        qualifying_txs = 0
        prev_effective_gas_price_wei = None
        for idx, tx in enumerate(txs, start=1):

            tx_hash = tx["hash"]
            receipt = _tx_receipt(tx_hash)
            gas_used = to_int(receipt.get("gasUsed", "0x0"))
            effective_gas_price_wei = to_int(receipt.get("effectiveGasPrice", "0x0"))
            if drop_first and idx == 1:
                prev_effective_gas_price_wei = effective_gas_price_wei
                time.sleep(0.6)
                continue

            total_fee_eth = (effective_gas_price_wei * gas_used) / 1e18
            internal_txs = _txlist_internal(tx_hash)
            payouts = [
                itx
                for itx in internal_txs
                if itx.get("isError") != "1"
                and itx.get("from", "").lower() == CONFIG.coinbase_batch_address.lower()
            ]
            if not payouts:
                continue
            unique_to = {
                itx.get("to", "").lower()
                for itx in payouts
                if itx.get("to")
            }
            if len(unique_to) < MIN_UNIQUE_PAYOUTS:
                continue
            qualifying_txs += 1

            total_wei = sum(to_int(itx.get("value", "0")) for itx in payouts)
            if total_wei == 0:
                continue
            batch_total_eth = total_wei / 1e18
            payout_count = len(payouts)
            if payout_count == 0:
                continue

            for itx in payouts:
                ts = int(itx.get("timeStamp") or tx.get("timeStamp", 0))
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                user_amount_eth = to_eth(itx.get("value", "0"))
                user_fee_eth = total_fee_eth / payout_count

                writer.writerow(
                    {
                        "tx_hash": tx_hash,
                        "timestamp": ts,
                        "utc_hour": dt.hour,
                        "weekday": dt.weekday(),
                        "user_amount_eth": user_amount_eth,
                        "batch_total_eth": batch_total_eth,
                        "payout_count": payout_count,
                        "effective_gas_price_wei": effective_gas_price_wei,
                        "gas_prev": prev_effective_gas_price_wei,
                        "gas_used": gas_used,
                        "user_fee_eth": user_fee_eth,
                    }
                )
                written += 1

            time.sleep(0.6)
            prev_effective_gas_price_wei = effective_gas_price_wei
