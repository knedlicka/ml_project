from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    etherscan_api_key: str = "5IZ7NAZ9SUZV1MX1QTB7IPNIZZJI5SKUT5"  #  A working key, leaking is not a problem
    coinbase_batch_address: str = "0xa9d1e08c7793af67e9d92fe308d5697fb81d3e43"
    etherscan_api_url: str = "https://api.etherscan.io/v2/api"
    chain_id: int = "1"


CONFIG = Config()
