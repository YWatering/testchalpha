"""Bounded, resumable Stage17 previews through the actual website API."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from .offline_index import CompositeOfflineFeatureIndex
from .stage17_prediction import ENGINE, LABEL, MAX_BATCH_SIZE


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def api(base, path, body=None):
    request = Request(base.rstrip("/") + path,
                      data=encoded(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as response:
        return json.load(response)


def validate_row(row, symbol, day, identity):
    if row.get("symbol") != symbol:
        raise ValueError("批量响应股票顺序或集合不一致")
    if row.get("status") == "query_unavailable":
        if not row.get("error_type") or not row.get("reason") or "result" in row:
            raise ValueError("不可预测成员必须保留失败原因，不能填零")
        return
    result = row["result"]
    research, params = result["research"], result["parameters"]
    if (row["status"] not in {"preview_ok", "insufficient_eligible_matches"}
            or row["status"] != result["status"] or result["mode"] != "stage17_weekly"
            or result["query"] != {"symbol": symbol, "date": day}
            or result["price_basis"] != "reconstructed"
            or any(research.get(key) != value for key, value in identity["research"].items())
            or any(params.get(key) != value for key, value in identity["parameters"].items())
            or result["model"]["name"] != "colproj"
            or result["model"]["index_version"] != identity["index_version"]
            or result["model"]["checkpoint_sha256"] is not None
            or any(item["date"] >= day or item["label_available_date"] > day for item in result["matches"])):
        raise ValueError("批量响应版本、参数或标签可见时间不一致")
    encoded(result)


class BatchJournal:
    """Atomic per-batch progress; a new version requires a new output file."""

    def __init__(self, path: Path, identity: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.identity = path, identity
        with sqlite3.connect(path) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables and not {"run_meta", "predictions"} <= tables:
                raise ValueError("输出文件不是阶段17预测断点，禁止修改其他数据库")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS run_meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS predictions (
                    signal_date TEXT NOT NULL,symbol TEXT NOT NULL,status TEXT NOT NULL,
                    payload TEXT NOT NULL,payload_sha256 TEXT NOT NULL,
                    PRIMARY KEY(signal_date,symbol));
            """)
            stored = connection.execute("SELECT value FROM run_meta WHERE key='identity'").fetchone()
            value = encoded(identity)
            if stored is not None and stored[0] != value:
                raise ValueError("批量断点的版本或参数已变化，必须使用新的输出路径")
            connection.execute("INSERT OR IGNORE INTO run_meta VALUES ('identity',?)", (value,))

    def existing(self):
        with sqlite3.connect(self.path) as connection:
            output = set()
            for day, symbol, payload, digest in connection.execute(
                    "SELECT signal_date,symbol,payload,payload_sha256 FROM predictions"):
                if hashlib.sha256(payload.encode()).hexdigest() != digest:
                    raise ValueError("批量断点记录哈希校验失败")
                validate_row(json.loads(payload), symbol, day, self.identity)
                output.add((day, symbol))
            return output

    def commit(self, day, symbols, response):
        if (response.get("status") != "preview_only" or response.get("date") != day
                or any(response["research"].get(key) != value
                       for key, value in self.identity["research"].items())
                or len(response.get("rows", [])) != len(symbols)):
            raise ValueError("批量响应研究状态或成员数不一致")
        for symbol, row in zip(symbols, response["rows"]):
            validate_row(row, symbol, day, self.identity)
        with sqlite3.connect(self.path) as connection:
            for symbol, row in zip(symbols, response["rows"]):
                payload = encoded(row)
                connection.execute("INSERT INTO predictions VALUES (?,?,?,?,?)",
                                   (day, symbol, row["status"], payload,
                                    hashlib.sha256(payload.encode()).hexdigest()))

    def summary(self, keys):
        counts = Counter()
        with sqlite3.connect(self.path) as connection:
            for day, symbol, status in connection.execute("SELECT signal_date,symbol,status FROM predictions"):
                if (day, symbol) in keys:
                    counts[status] += 1
        completed = sum(counts.values())
        return {"target_stock_weeks": len(keys), "recorded_stock_weeks": completed,
                "remaining_stock_weeks": len(keys) - completed, "status_counts": dict(counts)}


def run_batches(*, journal, pool, options, base_url, batch_size, max_queries, request_api=api):
    if not 1 <= batch_size <= MAX_BATCH_SIZE or max_queries < 0:
        raise ValueError(f"batch_size必须为1至{MAX_BATCH_SIZE}，max_queries不得小于0")
    existing = journal.existing()
    pending = [key for key in pool if key not in existing]
    if max_queries:
        pending = pending[:max_queries]
    cursor = 0
    while cursor < len(pending):
        day = pending[cursor][0]
        chunk = []
        while cursor < len(pending) and pending[cursor][0] == day and len(chunk) < batch_size:
            chunk.append(pending[cursor][1])
            cursor += 1
        started = perf_counter()
        response = request_api(base_url, "/api/stage17/predict-batch", {**options, "date": day, "symbols": chunk})
        journal.commit(day, chunk, response)
        print(f"{day}: committed {len(chunk)}, this invocation {cursor}/{len(pending)}, "
              f"{perf_counter() - started:.2f}s", flush=True)
    return {**journal.summary(set(pool)), "already_recorded_stock_weeks": len(existing & set(pool)),
            "newly_recorded_stock_weeks": cursor}


def sample_completed_predictions(connection, selected, count):
    """Spread cache roundtrips across dates and security positions, not just day one."""
    if count <= 0:
        return []
    days = {day for day, _ in selected}
    groups = [(day, size) for day, size in connection.execute(
        "SELECT signal_date,COUNT(*) FROM predictions WHERE status='preview_ok' GROUP BY signal_date ORDER BY signal_date")
              if day in days]
    if not groups:
        return []
    positions = sorted({round(i * (len(groups) - 1) / max(1, min(count, len(groups)) - 1))
                        for i in range(min(count, len(groups)))})
    output = []
    for number, position in enumerate(positions):
        day, size = groups[position]
        offset = round((number % 3) * (size - 1) / 2)
        symbol, payload = connection.execute(
            "SELECT symbol,payload FROM predictions WHERE signal_date=? AND status='preview_ok' ORDER BY symbol LIMIT 1 OFFSET ?",
            (day, offset)).fetchone()
        if (day, symbol) in selected:
            output.append((day, symbol, payload))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8017")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-queries", type=int, default=64, help="0 explicitly permits the whole selected range")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--verify-samples", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage17/colproj-preview-batch.sqlite3"))
    parser.add_argument("--audit-output", type=Path, default=Path("research/stage17/website_batch_audit.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output, audit_path = (root / args.output).resolve(), (root / args.audit_output).resolve()
    if (not output.is_relative_to(root / "data/processed/stage17") or output.suffix != ".sqlite3"
            or audit_path.parent != root / "research/stage17" or audit_path.suffix != ".json"
            or not audit_path.name.startswith("website_") or args.start > args.end
            or args.verify_samples < 0):
        parser.error("invalid date range or local preview output paths")
    contract = json.loads((root / "research/stage17/input_contract.json").read_text())
    audit = json.loads((root / "research/stage17/candidate_membership_audit.json").read_text())
    pool_path = (root / audit["weekly_pool_file"]).resolve()
    if (not pool_path.is_relative_to(root / "data/processed/stage17")
            or audit.get("historical_pool_accepted") is not False
            or audit["raw_source_hash"] != contract["raw_source_hash"]
            or audit["reconstructed_source_hash"] != contract["reconstructed_source_hash"]
            or hashlib.sha256(pool_path.read_bytes()).hexdigest() != audit["weekly_pool_sha256"]):
        raise ValueError("候选成员表哈希不一致")
    with pool_path.open(encoding="utf-8-sig", newline="") as handle:
        pool = sorted((row["signal_date"], row["symbol"]) for row in csv.DictReader(handle)
                      if str(args.start) <= row["signal_date"] <= str(args.end))
    if not pool or len(set(pool)) != len(pool):
        raise ValueError("范围内没有候选成员或成员重复")
    manifest_path = root / contract["index_manifests"]["colproj"]
    manifest = json.loads(manifest_path.read_text())
    index = CompositeOfflineFeatureIndex([manifest_path.parent / path for path in manifest["indexes"]])
    status = api(args.base_url, "/api/stage17/status")
    required = {"source_hash": contract["reconstructed_source_hash"], "raw_source_hash": contract["raw_source_hash"],
                "membership_sha256": audit["weekly_pool_sha256"], "prediction_label": LABEL,
                "retrieval_engine": ENGINE, "historical_pool_accepted": False, "formal_backtest_allowed": False}
    if (not status.get("available") or status.get("active_models") != ["colproj"]
            or any(status.get(key) != value for key, value in required.items())
            or status["models"]["colproj"]["index_version"] != index.version_id
            or index.source_hash != required["source_hash"]):
        raise ValueError("网站未使用本次固定的ColProj输入或仍为旧服务")
    options = {"model": "colproj", "month_weight": 1, "week_weight": 1,
               "top_k": args.top_k, "embargo_trading_days": 3}
    identity = {"format": "stage17-preview-batch-v1", "research": required,
                "index_version": index.version_id,
                "parameters": {**options, "retrieval_engine": ENGINE, "day_weight": 1,
                               "prediction_label": LABEL, "similarity_temperature": status["similarity_temperature"]}}
    journal = BatchJournal(output, identity)
    started = perf_counter()
    summary = run_batches(journal=journal, pool=pool, options=options, base_url=args.base_url,
                          batch_size=args.batch_size, max_queries=args.max_queries)
    comparisons = []
    selected = set(pool)
    with sqlite3.connect(output) as connection:
        for day, symbol, payload in sample_completed_predictions(connection, selected, args.verify_samples):
            stored = json.loads(payload)["result"]
            web = api(args.base_url, "/api/retrieval/search", {
                **options, "mode": "stage17_weekly", "symbol": symbol, "date": day})
            trace = [{k: v for k, v in row.items() if k not in {"charts", "future_chart"}} for row in web["matches"]]
            if (trace != stored["matches"] or web["statistics"] != stored["statistics"]
                    or web["parameters"] != stored["parameters"] or web["research"] != stored["research"]
                    or web["model"] != stored["model"]):
                raise ValueError(f"网页单次查询与批量结果不一致: {day} {symbol}")
            comparisons.append({"date": day, "symbol": symbol, "identical": True,
                                "website_cache_hit": web["performance"]["result_cache_hit"],
                                "match_trace_sha256": hashlib.sha256(encoded(trace).encode()).hexdigest()})
    report = {"format": "stage17-website-batch-audit-v1", "status": "preview_only",
              "selection": {"start": str(args.start), "end": str(args.end)}, "identity": identity,
              **summary, "elapsed_seconds": round(perf_counter() - started, 3),
              "parity_samples": comparisons, "parity_scope": "website_cache_roundtrip_and_synthetic_cold_scan_tests",
              "formal_backtest_performed": False, "strategy_returns_generated": False,
              "local_journal": str(output.relative_to(root)), "warnings": status["warnings"]}
    audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
