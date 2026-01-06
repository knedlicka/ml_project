import argparse
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import CONFIG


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
    session: requests.Session,
    params: Dict[str, str],
    timeout: float,
    rate_sleep: float = 1.0,
    max_retries: int = 5,
) -> Dict:
    params = {
        **params,
        "apikey": CONFIG.etherscan_api_key,
        "chainid": str(CONFIG.chain_id),
    }
    for attempt in range(1, max_retries + 1):
        resp = session.get(CONFIG.etherscan_api_url, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if "status" in data and data.get("status") not in ("1", 1):
            message = data.get("message", "")
            result = str(data.get("result", ""))
            if "No transactions found" in message:
                return {"result": []}
            if "rate limit" in result.lower():
                time.sleep(rate_sleep * attempt)
                continue
            raise RuntimeError(f"Etherscan error: {data}")
        return data
    raise RuntimeError("Etherscan error: rate limit retries exceeded")


def _eth_eur_rate_by_date(session: requests.Session, date_str: str, timeout: float) -> float:
    try:
        resp = session.get(
            "https://api.coingecko.com/api/v3/coins/ethereum/history",
            params={"date": date_str, "localization": "false"},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        rate = data.get("market_data", {}).get("current_price", {}).get("eur")
        return float(rate)
    except requests.HTTPError:
        dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        start_ms = int(dt.timestamp() * 1000)
        end_ms = int((dt.timestamp() + 86400) * 1000)
        resp = session.get(
            "https://api.binance.com/api/v3/klines",
            params={
                "symbol": "ETHEUR",
                "interval": "1d",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 1,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        close_price = float(data[0][4])
        return close_price


def _tx_receipt(
    session: requests.Session, tx_hash: str, timeout: float, rate_sleep: float
) -> Dict:
    params = {
        "module": "proxy",
        "action": "eth_getTransactionReceipt",
        "txhash": tx_hash,
    }
    data = _etherscan_get(session, params, timeout, rate_sleep=rate_sleep)
    return data.get("result", {})


def _txlist_internal(
    session: requests.Session, tx_hash: str, timeout: float, rate_sleep: float
) -> List[Dict]:
    params = {
        "module": "account",
        "action": "txlistinternal",
        "txhash": tx_hash,
    }
    data = _etherscan_get(session, params, timeout, rate_sleep=rate_sleep)
    return data.get("result", [])


def _tx_by_hash(
    session: requests.Session, tx_hash: str, timeout: float, rate_sleep: float
) -> Dict:
    params = {
        "module": "proxy",
        "action": "eth_getTransactionByHash",
        "txhash": tx_hash,
    }
    data = _etherscan_get(session, params, timeout, rate_sleep=rate_sleep)
    return data.get("result", {})


def _txlist(
    session: requests.Session,
    address: str,
    start_block: int,
    end_block: int,
    timeout: float,
    rate_sleep: float,
    sort: str = "desc",
    page: int = 1,
    offset: int = 1,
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
    data = _etherscan_get(session, params, timeout, rate_sleep=rate_sleep)
    return data.get("result", [])


def _previous_batch_gas_price(
    session: requests.Session,
    batch_address: str,
    block_number_hex: str,
    timeout: float,
    rate_sleep: float,
) -> Optional[int]:
    if not batch_address:
        return None
    block_number = to_int(block_number_hex)
    if block_number <= 0:
        return None
    prev_txs = _txlist(
        session,
        batch_address,
        start_block=0,
        end_block=block_number - 1,
        timeout=timeout,
        rate_sleep=rate_sleep,
        sort="desc",
        page=1,
        offset=1,
    )
    if not prev_txs:
        return None
    prev_hash = prev_txs[0].get("hash")
    if not prev_hash:
        return None
    receipt = _tx_receipt(session, prev_hash, timeout, rate_sleep)
    return to_int(receipt.get("effectiveGasPrice", "0x0"))


def _block_by_number(
    session: requests.Session, block_number_hex: str, timeout: float, rate_sleep: float
) -> Dict:
    params = {
        "module": "proxy",
        "action": "eth_getBlockByNumber",
        "tag": block_number_hex,
        "boolean": "false",
    }
    data = _etherscan_get(session, params, timeout, rate_sleep=rate_sleep)
    return data.get("result", {})


def to_int(value: str) -> int:
    return int(value, 16) if isinstance(value, str) and value.startswith("0x") else int(value)


def _to_seconds(ts_value) -> Optional[int]:
    if pd.isna(ts_value):
        return None
    ts_int = int(ts_value)
    return ts_int


def _batch_timestamp_from_internal(internal_txs: List[Dict]) -> Optional[int]:
    for itx in internal_txs:
        ts = itx.get("timeStamp")
        if ts:
            return int(ts)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)
    timeout = 60.0
    rate_sleep = 1.0
    session = _build_session(5)

    rows = []
    rate_cache: Dict[str, float] = {}
    for idx, row in df.iterrows():
        tx_hash = row["tx_hash"]

        receipt = _tx_receipt(session, tx_hash, timeout, rate_sleep)
        effective_gas_price_wei = to_int(receipt.get("effectiveGasPrice", "0x0"))
        gas_used = to_int(receipt.get("gasUsed", "0x0"))

        internal_txs = _txlist_internal(session, tx_hash, timeout, rate_sleep)
        payouts = [
            itx for itx in internal_txs if itx.get("isError") != "1"
        ]
        if CONFIG.coinbase_batch_address:
            filtered = [
                itx
                for itx in payouts
                if itx.get("from", "").lower()
                == CONFIG.coinbase_batch_address.lower()
            ]
            if not filtered and payouts:
                pass
            else:
                payouts = filtered

        payout_count = len(payouts)
        batch_total_wei = sum(to_int(itx.get("value", "0")) for itx in payouts)
        batch_total_eth = batch_total_wei / 1e18 if batch_total_wei else 0.0

        tx = _tx_by_hash(session, tx_hash, timeout, rate_sleep)
        batch_ts = _batch_timestamp_from_internal(internal_txs)
        if batch_ts is None:
            block_number = tx.get("blockNumber")
            if block_number:
                block = _block_by_number(session, block_number, timeout, rate_sleep)
                batch_ts = int(block.get("timestamp", "0x0"), 16)
            gas_prev = _previous_batch_gas_price(
                session,
                CONFIG.coinbase_batch_address,
                tx.get("blockNumber", "0x0"),
                timeout,
                rate_sleep,
            )

        row_data = {
            **row.to_dict(),
            "batch_timestamp": batch_ts,
            "effective_gas_price_wei": effective_gas_price_wei,
            "gas_used": gas_used,
            "payout_count": payout_count,
            "batch_total_eth": batch_total_eth,
            "gas_prev": gas_prev,
        }

        init_ts_raw = row.get("withdrawal_init_timestamp")
        init_ts_s = _to_seconds(init_ts_raw)
        if init_ts_s is not None:
            dt = datetime.fromtimestamp(init_ts_s, tz=timezone.utc)
            date_key = dt.strftime("%Y-%m-%d")
            if date_key not in rate_cache:
                rate_cache[date_key] = _eth_eur_rate_by_date(
                    session, date_key, timeout
                )
            eth_eur_rate = rate_cache[date_key]
            fee_eur = row.get("network_fee_eur")
            if pd.notna(fee_eur):
                row_data["eth_eur_rate"] = eth_eur_rate
                row_data["network_fee_eth"] = float(fee_eur) / eth_eur_rate

        rows.append(row_data)

        if idx < len(df) - 1:
            time.sleep(0.6)

    out = pd.DataFrame(rows)

    if "withdrawal_init_timestamp" in out.columns:
        init_ts_s = out["withdrawal_init_timestamp"].apply(_to_seconds)
        dt = pd.to_datetime(init_ts_s, unit="s", utc=True)
        out["utc_hour"] = dt.dt.hour.astype(int)
        out["weekday"] = dt.dt.weekday.astype(int)

    out.to_csv(args.out_csv, index=False)
