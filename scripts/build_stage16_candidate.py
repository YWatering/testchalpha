"""Create a non-production Stage 16 SQLite snapshot from audited XLSX rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from kline_retrieval.data_sync import build_instrument_metadata
from kline_retrieval.sqlite_store import SCHEMA, _ensure_optional_columns


def build(audit_db: Path, current_db: Path, output_db: Path, source_report: Path) -> dict[str, object]:
    if output_db.exists():
        raise FileExistsError(f"Candidate already exists; refusing to overwrite: {output_db}")
    source = json.loads(source_report.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(
        json.dumps(source["source_files"], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    output_db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(output_db, timeout=120)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)
    _ensure_optional_columns(db)
    db.execute("ATTACH DATABASE ? AS audited", (str(audit_db.resolve()),))
    db.execute("ATTACH DATABASE ? AS current", (str(current_db.resolve()),))
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            INSERT INTO daily_bars(symbol,date,open,high,low,close,volume,amount,return_rate,pre_close)
            SELECT symbol,date,open,high,low,close,volume,amount,return_rate,pre_close
            FROM audited.stage_rows
            WHERE substr(symbol,1,3) NOT IN ('200','201','900')
        """)
        symbols = [row[0] for row in db.execute("SELECT DISTINCT symbol FROM daily_bars ORDER BY symbol")]
        generated = {item["symbol"]: item for item in build_instrument_metadata(symbols)}
        existing = {
            symbol: (name, exchange, board, status)
            for symbol, name, exchange, board, status in db.execute(
                "SELECT symbol,name,exchange,board,status FROM current.instruments"
            )
        }
        db.executemany(
            "INSERT INTO instruments(symbol,name,exchange,board,status) VALUES(?,?,?,?,?)",
            [
                (
                    symbol,
                    existing[symbol][0] if symbol in existing and existing[symbol][0] != symbol else generated[symbol]["name"],
                    existing[symbol][1] if symbol in existing else generated[symbol]["exchange"],
                    existing[symbol][2] if symbol in existing else generated[symbol]["board"],
                    existing[symbol][3] if symbol in existing else generated[symbol]["status"],
                )
                for symbol in symbols
            ],
        )
        stats = db.execute("SELECT COUNT(*),COUNT(DISTINCT symbol),MIN(date),MAX(date) FROM daily_bars").fetchone()
        manifest = {
            "provider": "csmar_local_xlsx",
            "source_hash": source_hash,
            "source_files": source["source_files"],
            "source_row_count": source["source_row_count_including_repeats"],
            "imported_rows": stats[0],
            "symbol_count": stats[1],
            "data_start_date": stats[2],
            "data_end_date": stats[3],
            "excluded_b_share_prefixes": ["200", "201", "900"],
            "exclusion_claim": "user states ST excluded; not independently verified from daily bars",
            "finance_industry_included": True,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "formal_database_modified": False,
        }
        for key, value in (
            ("source_hash", source_hash),
            ("updated_at_utc", manifest["created_at_utc"]),
            ("manifest", json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
        ):
            db.execute("INSERT INTO dataset_meta(key,value) VALUES(?,?)", (key, str(value)))
        db.commit()
        db.execute("PRAGMA optimize")
        return manifest
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-db", type=Path, default=Path("tmp/stage16_audit.sqlite3"))
    parser.add_argument("--current-db", type=Path, default=Path("data/processed/csmar_a_share_daily.sqlite3"))
    parser.add_argument("--output-db", type=Path, default=Path("tmp/stage16_candidate.sqlite3"))
    parser.add_argument("--source-report", type=Path, default=Path("research/stage16/全量行情对账.json"))
    args = parser.parse_args()
    result = build(args.audit_db, args.current_db, args.output_db, args.source_report)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
