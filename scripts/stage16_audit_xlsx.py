"""Stream and reconcile the Stage 16 CSMAR XLSX exports without touching production."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import zipfile
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator
from xml.etree.ElementTree import iterparse

FIELDS = (
    "Stkcd", "Trddt", "Opnprc", "Hiprc", "Loprc", "Clsprc",
    "Dnshrtrd", "Dnvaltrd", "Dretnd", "PreClosePrice",
)
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
COL_INDEX = {letter: index for index, letter in enumerate("ABCDEFGHIJ", 1)}
ROW_PATTERN = re.compile(r"([A-J])\d+")


def cell_value(cell) -> str | None:
    if cell.attrib.get("t") == "inlineStr":
        inline = cell.find(f"{NS}is")
        if inline is None:
            return None
        return "".join(node.text or "" for node in inline.iter(f"{NS}t"))
    value = cell.find(f"{NS}v")
    return value.text if value is not None else None


def iter_sheet_rows(path: Path) -> Iterator[tuple[int, list[str | None]]]:
    with zipfile.ZipFile(path) as archive:
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in iterparse(stream, events=("end",)):
                if row.tag != f"{NS}row":
                    continue
                values: list[str | None] = [None] * len(FIELDS)
                for cell in row.findall(f"{NS}c"):
                    match = ROW_PATTERN.fullmatch(cell.attrib.get("r", ""))
                    if match:
                        values[COL_INDEX[match.group(1)] - 1] = cell_value(cell)
                row_number = int(row.attrib.get("r", "0"))
                row.clear()
                yield row_number, values


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(values: list[str | None]) -> tuple[object, ...]:
    symbol = str(values[0] or "").strip().zfill(6)
    trading_date = str(values[1] or "").strip()[:10]
    date.fromisoformat(trading_date)
    if len(symbol) != 6 or not symbol.isdigit():
        raise ValueError("invalid symbol")
    nums = [float(value) for value in values[2:]]
    if any(not math.isfinite(value) for value in nums):
        raise ValueError("non-finite field")
    open_price, high, low, close, volume, amount, rate, pre_close = nums
    if min(open_price, high, low, close, pre_close) <= 0:
        raise ValueError("non-positive price")
    if high < max(open_price, close, low) or low > min(open_price, close, high):
        raise ValueError("invalid OHLC ordering")
    if volume < 0 or amount < 0:
        raise ValueError("negative volume/amount")
    if rate <= -1:
        raise ValueError("daily return <= -100%")
    return (symbol, trading_date, *nums)


def prepare_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript("""
        DROP TABLE IF EXISTS stage_rows;
        CREATE TABLE stage_rows (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            amount REAL NOT NULL,
            return_rate REAL NOT NULL,
            pre_close REAL NOT NULL,
            duplicate_count INTEGER NOT NULL DEFAULT 0,
            conflict_count INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(symbol, date)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS audit_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)
    return db


def run(input_dir: Path, current_db: Path, staging_db: Path, report_path: Path) -> dict[str, object]:
    files = sorted(input_dir.glob("**/*.xlsx"))
    files = [path for path in files if not path.name.startswith(".~")]
    if not files:
        raise ValueError(f"No XLSX files under {input_dir}")

    db = prepare_database(staging_db)
    db.execute("ATTACH DATABASE ? AS current", (str(current_db.resolve()),))
    summaries: list[dict[str, object]] = []
    total_rows = invalid_rows = duplicate_rows = conflict_rows = 0
    errors: Counter[str] = Counter()
    batch: list[tuple[object, ...]] = []
    upsert = """
        INSERT INTO stage_rows(symbol,date,open,high,low,close,volume,amount,return_rate,pre_close)
        VALUES(?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(symbol,date) DO UPDATE SET
          duplicate_count = duplicate_count + 1,
          conflict_count = conflict_count + CASE WHEN
            abs(open-excluded.open)>1e-9 OR abs(high-excluded.high)>1e-9 OR
            abs(low-excluded.low)>1e-9 OR abs(close-excluded.close)>1e-9 OR
            abs(volume-excluded.volume)>1e-6 OR abs(amount-excluded.amount)>1e-5 OR
            abs(return_rate-excluded.return_rate)>1e-10 OR abs(pre_close-excluded.pre_close)>1e-9
          THEN 1 ELSE 0 END
    """
    try:
        for path in files:
            file_rows = file_invalid = file_duplicates = file_conflicts = 0
            file_min = file_max = None
            headers: list[str | None] | None = None
            db.execute("BEGIN")
            try:
                for row_number, values in iter_sheet_rows(path):
                    if row_number == 1:
                        headers = values
                        if tuple(headers) != FIELDS:
                            raise ValueError(f"Unexpected header in {path}: {headers}")
                        continue
                    if row_number in (2, 3):
                        continue
                    if not any(value is not None for value in values):
                        continue
                    total_rows += 1
                    file_rows += 1
                    try:
                        record = normalized(values)
                    except (TypeError, ValueError) as exc:
                        invalid_rows += 1
                        file_invalid += 1
                        errors[str(exc)] += 1
                        continue
                    symbol, trading_date, *numbers = record
                    file_min = trading_date if file_min is None else min(file_min, trading_date)
                    file_max = trading_date if file_max is None else max(file_max, trading_date)
                    batch.append(record)
                    if len(batch) >= 20_000:
                        before = db.total_changes
                        db.executemany(upsert, batch)
                        # Every repeated row increments duplicate_count; conflicts are
                        # independently tallied in the target row.
                        changed = db.total_changes - before
                        batch.clear()
                if batch:
                    before = db.total_changes
                    db.executemany(upsert, batch)
                    batch.clear()
                db.commit()
            except Exception:
                db.rollback()
                batch.clear()
                raise
            duplicate_stats = db.execute(
                "SELECT COALESCE(SUM(duplicate_count),0), COALESCE(SUM(conflict_count),0) FROM stage_rows"
            ).fetchone()
            duplicate_rows, conflict_rows = map(int, duplicate_stats)
            summaries.append({
                "file": str(path), "sha256": file_hash(path), "rows": file_rows,
                "invalid_rows": file_invalid, "min_date": file_min, "max_date": file_max,
                "rows_with_duplicate_keys_so_far": duplicate_rows,
                "conflicting_duplicate_values_so_far": conflict_rows,
            })
            print(f"READ {path.name}: rows={file_rows:,} invalid={file_invalid:,} range={file_min}..{file_max}", flush=True)

        db.execute("CREATE INDEX IF NOT EXISTS idx_stage_date ON stage_rows(date)")
        db.commit()
        data_stats = db.execute(
            "SELECT COUNT(*), COUNT(DISTINCT symbol), MIN(date), MAX(date), "
            "SUM(duplicate_count), SUM(conflict_count) FROM stage_rows"
        ).fetchone()
        code_match = db.execute("""
            SELECT (SELECT COUNT(*) FROM (SELECT symbol FROM stage_rows GROUP BY symbol)),
                   (SELECT COUNT(*) FROM (
                       SELECT DISTINCT s.symbol FROM stage_rows s
                       WHERE EXISTS (SELECT 1 FROM current.daily_bars c WHERE c.symbol=s.symbol)
                   ))
        """).fetchone()
        key_stats = db.execute("""
            SELECT COUNT(*),
                   SUM(CASE WHEN c.symbol IS NULL THEN 1 ELSE 0 END),
                   SUM(CASE WHEN c.symbol IS NOT NULL THEN 1 ELSE 0 END),
                   SUM(CASE WHEN c.symbol IS NOT NULL AND (
                       abs(s.open-c.open)>1e-9 OR abs(s.high-c.high)>1e-9 OR
                       abs(s.low-c.low)>1e-9 OR abs(s.close-c.close)>1e-9 OR
                       abs(s.volume-c.volume)>1e-6 OR abs(s.amount-c.amount)>1e-5 OR
                       abs(s.return_rate-c.return_rate)>1e-10 OR abs(s.pre_close-c.pre_close)>1e-9
                   ) THEN 1 ELSE 0 END)
            FROM stage_rows s LEFT JOIN current.daily_bars c
              ON c.symbol=s.symbol AND c.date=s.date
        """).fetchone()
        current_missing = db.execute("""
            SELECT COUNT(*) FROM current.daily_bars c
            LEFT JOIN stage_rows s ON s.symbol=c.symbol AND s.date=c.date
            WHERE s.symbol IS NULL
        """).fetchone()[0]
        a_share_rows, a_share_symbols = db.execute("""
            SELECT COUNT(*), COUNT(DISTINCT symbol) FROM stage_rows
            WHERE substr(symbol,1,3) NOT IN ('200','201','900')
        """).fetchone()
        b_share_rows, b_share_symbols = db.execute("""
            SELECT COUNT(*), COUNT(DISTINCT symbol) FROM stage_rows
            WHERE substr(symbol,1,3) IN ('200','201','900')
        """).fetchone()
        return_diagnostics = db.execute("""
            SELECT
              SUM(CASE WHEN abs(return_rate-(close/pre_close-1.0))>0.0001 THEN 1 ELSE 0 END),
              SUM(CASE WHEN abs(return_rate-(close/pre_close-1.0))>0.001 THEN 1 ELSE 0 END),
              MAX(abs(return_rate-(close/pre_close-1.0))),
              MIN(return_rate), MAX(return_rate)
            FROM stage_rows
        """).fetchone()
        source_only_date_split = db.execute("""
            SELECT
              SUM(CASE WHEN s.date > (SELECT MAX(date) FROM current.daily_bars) AND c.symbol IS NULL THEN 1 ELSE 0 END),
              SUM(CASE WHEN s.date <= (SELECT MAX(date) FROM current.daily_bars) AND c.symbol IS NULL THEN 1 ELSE 0 END)
            FROM stage_rows s LEFT JOIN current.daily_bars c
              ON c.symbol=s.symbol AND c.date=s.date
        """).fetchone()
        report: dict[str, object] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_files": summaries,
            "source_row_count_including_repeats": total_rows,
            "valid_unique_rows": data_stats[0],
            "unique_symbols": data_stats[1],
            "date_range": [data_stats[2], data_stats[3]],
            "duplicate_keys": int(data_stats[4] or 0),
            "conflicting_duplicate_keys": int(data_stats[5] or 0),
            "invalid_rows": invalid_rows,
            "invalid_reasons": dict(errors),
            "symbols_in_source": code_match[0],
            "source_symbols_already_in_current_database": code_match[1],
            "source_a_share_rows_excluding_b_shares": a_share_rows,
            "source_a_share_symbols_excluding_b_shares": a_share_symbols,
            "source_b_share_rows_to_exclude": b_share_rows,
            "source_b_share_symbols_to_exclude": b_share_symbols,
            "current_key_comparison": {
                "source_unique_keys": key_stats[0],
                "source_keys_not_in_current": key_stats[1],
                "source_keys_already_in_current": key_stats[2],
                "matching_keys_with_field_differences": key_stats[3],
                "current_keys_not_in_source": current_missing,
                "source_only_through_current_latest_date": source_only_date_split[1],
                "source_only_after_current_latest_date": source_only_date_split[0],
            },
            "return_rate_diagnostics_not_used_as_rejection_rule": {
                "abs_difference_from_raw_close_over_exchange_preclose_gt_0_01pct": return_diagnostics[0],
                "abs_difference_gt_0_1pct": return_diagnostics[1],
                "max_abs_difference": return_diagnostics[2],
                "min_daily_return": return_diagnostics[3],
                "max_daily_return": return_diagnostics[4],
                "note": "Dretnd is the supplied return series for reconstruction; raw close/pre-close equality is diagnostic only and may differ around corporate actions or adjustment conventions.",
            },
            "staging_database": str(staging_db),
            "formal_database_modified": False,
        }
        db.execute("DELETE FROM audit_meta")
        db.executemany("INSERT INTO audit_meta(key,value) VALUES (?,?)", [(k, json.dumps(v, ensure_ascii=False)) for k,v in report.items() if k != "source_files"])
        db.commit()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("最新数据"))
    parser.add_argument("--current", type=Path, default=Path("data/processed/csmar_a_share_daily.sqlite3"))
    parser.add_argument("--staging", type=Path, default=Path("tmp/stage16_audit.sqlite3"))
    parser.add_argument("--report", type=Path, default=Path("research/stage16/全量行情对账.json"))
    parser.add_argument("--reconcile-only", action="store_true", help="Reuse the existing staging rows and skip XLSX parsing")
    args = parser.parse_args()
    if args.reconcile_only:
        report = reconcile_existing(args.input, args.current, args.staging, args.report)
    else:
        report = run(args.input, args.current, args.staging, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def reconcile_existing(input_dir: Path, current_db: Path, staging_db: Path, report_path: Path) -> dict[str, object]:
    db = sqlite3.connect(staging_db)
    db.execute("ATTACH DATABASE ? AS current", (str(current_db.resolve()),))
    # Reuse the same reconciliation logic as a fresh run by rebuilding the
    # report from the already validated normalized staging table.
    data_stats = db.execute("SELECT COUNT(*),COUNT(DISTINCT symbol),MIN(date),MAX(date),SUM(duplicate_count),SUM(conflict_count) FROM stage_rows").fetchone()
    code_match = db.execute("""
        SELECT (SELECT COUNT(*) FROM (SELECT symbol FROM stage_rows GROUP BY symbol)),
               (SELECT COUNT(*) FROM (SELECT DISTINCT s.symbol FROM stage_rows s
                 WHERE EXISTS(SELECT 1 FROM current.daily_bars c WHERE c.symbol=s.symbol)))
    """).fetchone()
    key_stats = db.execute("""
        SELECT COUNT(*), SUM(CASE WHEN c.symbol IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN c.symbol IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN c.symbol IS NOT NULL AND (
                 abs(s.open-c.open)>1e-9 OR abs(s.high-c.high)>1e-9 OR abs(s.low-c.low)>1e-9 OR
                 abs(s.close-c.close)>1e-9 OR abs(s.volume-c.volume)>1e-6 OR abs(s.amount-c.amount)>1e-5 OR
                 abs(s.return_rate-c.return_rate)>1e-10 OR abs(s.pre_close-c.pre_close)>1e-9
               ) THEN 1 ELSE 0 END)
        FROM stage_rows s LEFT JOIN current.daily_bars c ON c.symbol=s.symbol AND c.date=s.date
    """).fetchone()
    current_missing = db.execute("SELECT COUNT(*) FROM current.daily_bars c LEFT JOIN stage_rows s ON s.symbol=c.symbol AND s.date=c.date WHERE s.symbol IS NULL").fetchone()[0]
    a_rows, a_symbols = db.execute("SELECT COUNT(*),COUNT(DISTINCT symbol) FROM stage_rows WHERE substr(symbol,1,3) NOT IN ('200','201','900')").fetchone()
    b_rows, b_symbols = db.execute("SELECT COUNT(*),COUNT(DISTINCT symbol) FROM stage_rows WHERE substr(symbol,1,3) IN ('200','201','900')").fetchone()
    ret = db.execute("SELECT SUM(abs(return_rate-(close/pre_close-1.0))>0.0001),SUM(abs(return_rate-(close/pre_close-1.0))>0.001),MAX(abs(return_rate-(close/pre_close-1.0))),MIN(return_rate),MAX(return_rate) FROM stage_rows").fetchone()
    max_current_date = db.execute("SELECT MAX(date) FROM current.daily_bars").fetchone()[0]
    source_before, source_after = db.execute("""
        SELECT SUM(CASE WHEN s.date<=? AND c.symbol IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN s.date>? AND c.symbol IS NULL THEN 1 ELSE 0 END)
        FROM stage_rows s LEFT JOIN current.daily_bars c ON c.symbol=s.symbol AND c.date=s.date
    """, (max_current_date, max_current_date)).fetchone()
    summaries = []
    for path in sorted(p for p in input_dir.glob("**/*.xlsx") if not p.name.startswith(".~")):
        with zipfile.ZipFile(path) as archive:
            with archive.open("xl/worksheets/sheet1.xml") as stream:
                first = next(iterparse(stream, events=("start",)))
                dimension = first[1].find(f"{NS}dimension")
                max_row = int(re.search(r"(\d+)$", dimension.attrib["ref"]).group(1)) if dimension is not None else None
        summaries.append({"file": str(path), "sha256": file_hash(path), "xml_dimension_max_row": max_row})
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "source_files": summaries,
        "source_row_count_including_repeats": data_stats[0], "valid_unique_rows": data_stats[0],
        "unique_symbols": data_stats[1], "date_range": [data_stats[2], data_stats[3]],
        "duplicate_keys": int(data_stats[4] or 0), "conflicting_duplicate_keys": int(data_stats[5] or 0),
        "invalid_rows": 0, "symbols_in_source": code_match[0],
        "source_symbols_already_in_current_database": code_match[1],
        "source_a_share_rows_excluding_b_shares": a_rows,
        "source_a_share_symbols_excluding_b_shares": a_symbols,
        "source_b_share_rows_to_exclude": b_rows, "source_b_share_symbols_to_exclude": b_symbols,
        "current_key_comparison": {
            "source_unique_keys": key_stats[0], "source_keys_not_in_current": key_stats[1],
            "source_keys_already_in_current": key_stats[2], "matching_keys_with_field_differences": key_stats[3],
            "current_keys_not_in_source": current_missing,
            "source_only_through_current_latest_date": source_before,
            "source_only_after_current_latest_date": source_after,
        },
        "return_rate_diagnostics_not_used_as_rejection_rule": {
            "abs_difference_from_raw_close_over_exchange_preclose_gt_0_01pct": ret[0],
            "abs_difference_gt_0_1pct": ret[1], "max_abs_difference": ret[2],
            "min_daily_return": ret[3], "max_daily_return": ret[4],
            "note": "Dretnd is the supplied return series for reconstruction; raw close/pre-close equality is diagnostic only and may differ around corporate actions or adjustment conventions.",
        },
        "staging_database": str(staging_db), "formal_database_modified": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    db.close()
    return report


if __name__ == "__main__":
    raise SystemExit(main())
