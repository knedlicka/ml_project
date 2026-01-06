## Examples
Transaction scraping from Etherscan:
- `python -m src.scrape_etherscan --out data/txs_scraped.csv --min-txs 300 --page-size 100 --max-txs 400 `

Training (3 different models):
- `python -m src.train --data data/txs.csv --outdir models`
- `python -m src.semi_supervised_train --labeled data/labeled_txs_enriched.csv --unlabeled data/txs.csv --target-col network_fee_eth --group-col tx_hash --outdir models`
- `python -m src.supervised_train --labeled data/labeled_txs_enriched.csv --unlabeled data/txs.csv --outdir models`

Predict (change accordingly):
   - `python -m src.supervised_predict --models models --timestamp 1767635959`
