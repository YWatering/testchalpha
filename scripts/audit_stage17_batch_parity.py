"""Recompute bounded real single-query searches without reading result caches."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from kline_retrieval.config import ProjectConfig
from kline_retrieval.market_data import MarketData
from kline_retrieval.offline_index import CompositeOfflineFeatureIndex
from kline_retrieval.stage17_batch import BatchJournal, encoded
from kline_retrieval.stage17_prediction import Stage17PredictionService, readonly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--journal", type=Path, default=Path("data/processed/stage17/colproj-preview-batch.sqlite3"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = (root / args.journal).resolve()
    if not path.is_relative_to(root / "data/processed/stage17") or not path.is_file() or not 1 <= args.samples <= 5:
        parser.error("requires an existing preview journal and 1 to 5 cold queries")
    with readonly(path) as connection:
        identity = json.loads(connection.execute("SELECT value FROM run_meta WHERE key='identity'").fetchone()[0])
        stored = [json.loads(row[0])["result"] for row in connection.execute(
            "SELECT payload FROM predictions WHERE signal_date=? AND status='preview_ok' ORDER BY symbol LIMIT ?",
            (args.date, args.samples))]
    BatchJournal(path, identity).existing()
    if len(stored) != args.samples:
        raise ValueError("not enough completed predictions for cold parity audit")
    contract = json.loads((root / "research/stage17/input_contract.json").read_text())
    manifest_path = root / contract["index_manifests"]["colproj"]
    manifest = json.loads(manifest_path.read_text())
    index = CompositeOfflineFeatureIndex([manifest_path.parent / item for item in manifest["indexes"]])
    config = ProjectConfig(data_path=root / contract["database"], price_basis="reconstructed",
                           stage17_config_path=root / "research/stage17/research_config.json")
    service = Stage17PredictionService(root=root, config=config, database=config.data_path,
                                      indexes={"colproj": index}, cache=None)
    if (identity["index_version"] != index.version_id or
            any(service.status().get(key) != value for key, value in identity["research"].items())):
        raise ValueError("journal versions differ from current website research service")
    records = []
    for result in stored:
        symbol = result["query"]["symbol"]
        market = MarketData.from_sqlite(config.data_path, symbols=(symbol,), price_basis="reconstructed")
        params = result["parameters"]
        single = service.predict(market, symbol=symbol, query_date=date.fromisoformat(args.date),
                                 model="colproj", month_weight=params["month_weight"], week_weight=params["week_weight"],
                                 top_k=params["top_k"], embargo_trading_days=params["embargo_trading_days"])
        if any(single[key] != result[key] for key in ("matches", "statistics", "parameters", "model", "research")):
            raise ValueError(f"cold exact search differs from batch: {symbol} {args.date}")
        records.append({"symbol": symbol, "date": args.date, "identical": True,
                        "single_performance": single["performance"], "batch_performance": result["performance"],
                        "match_trace_sha256": hashlib.sha256(encoded(single["matches"]).encode()).hexdigest()})
        print(f"Cold single/batch parity passed: {symbol} {args.date}", flush=True)
    audit = {"format": "stage17-cold-batch-parity-v1", "status": "preview_only",
             "identity": identity, "queries": records, "formal_backtest_performed": False,
             "cache_disabled_for_single_recomputation": True}
    payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    for name in ("website_cold_batch_parity.json", f"website_cold_batch_parity-{args.date}.json"):
        (root / "research/stage17" / name).write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
