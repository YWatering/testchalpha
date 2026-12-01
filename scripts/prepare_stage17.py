"""Prepare the latest-data research calendar and probe membership sources, not a backtest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from dataclasses import asdict
from datetime import date
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage15_weekly import build_weekly_schedule, load_market_dates
from kline_retrieval.stage17_inputs import verify_inputs
from kline_retrieval.stage17_portfolio import portfolio_valuation_dates


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def probe_sources(root: Path) -> dict:
    import pandas as pd
    import requests
    from bs4 import BeautifulSoup

    official = "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/000300cons.xls"
    cni = "https://www.cnindex.com.cn/sample-detail/download-history?indexcode=000300"
    sina = "https://vip.stock.finance.sina.com.cn/corp/view/vII_HistoryComponent.php?page=7&indexid=000300"
    results = []
    for source, url in (("csindex_official_snapshot", official), ("cni_history_probe", cni),
                        ("sina_last_history_page_probe", sina)):
        row = {"source": source, "url": url, "historical_pool_accepted": False}
        try:
            response = requests.get(url, timeout=(5, 12))
            row.update(http_status=response.status_code, bytes=len(response.content))
            response.raise_for_status()
            if source == "csindex_official_snapshot":
                frame = pd.read_excel(BytesIO(response.content), dtype=str)
                if len(frame.columns) != 9 or len(frame) != 300:
                    raise ValueError("unexpected official snapshot shape")
                raw = root / "data/raw/stage17/000300cons.xls"
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_bytes(response.content)
                row.update(sha256=hashlib.sha256(response.content).hexdigest(),
                           local_file=str(raw.relative_to(root)), rows=len(frame),
                           snapshot_dates=sorted(frame.iloc[:, 0].unique().tolist()),
                           reason="single dated snapshot; not a historical membership series")
                symbols = [str(value).zfill(6) for value in frame.iloc[:, 4]]
                if len(set(symbols)) != 300 or any(len(s) != 6 or not s.isdigit() for s in symbols):
                    raise ValueError("invalid snapshot symbols")
                database = root / "tmp/stage16_candidate.sqlite3"
                with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
                    covered = {symbol for symbol, in connection.execute(
                        "SELECT DISTINCT symbol FROM daily_bars WHERE symbol IN ("
                        + ",".join("?" for _ in symbols) + ")", symbols)}
                row.update(latest_database_covered=len(covered),
                           latest_database_missing=sorted(set(symbols) - covered))
            elif source == "cni_history_probe":
                row["reason"] = ("endpoint returned no data" if "暂无数据" in response.text
                                 else "response not verified as complete historical membership")
            else:
                text = response.content.decode("gb18030", errors="replace")
                soup = BeautifulSoup(text, "html.parser")
                dates = []
                for cell in soup.select("td"):
                    value = cell.get_text(strip=True)
                    try:
                        dates.append(date.fromisoformat(value).isoformat())
                    except ValueError:
                        pass
                row.update(observed_date_min=min(dates) if dates else None,
                           observed_date_max=max(dates) if dates else None,
                           reason="secondary page only; completeness and announcement boundaries not verified")
        except (requests.RequestException, ValueError, ImportError, OSError) as exc:
            row.update(status="unavailable", error=f"{type(exc).__name__}: {str(exc)[:250]}")
        results.append(row)
    return {"format": "stage17-membership-source-probe-v1",
            "status": "historical_membership_not_verified", "sources": results,
            "backtest_performed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-sources", action="store_true")
    args = parser.parse_args()
    output = ROOT / "research/stage17"
    contract = json.loads((output / "input_contract.json").read_text(encoding="utf-8"))
    checked = verify_inputs(contract, ROOT)
    write_json(output / "input_check.json", checked)
    database = ROOT / contract["database"]
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        dates = load_market_dates(connection)
    schedule = build_weekly_schedule(dates, start_date="2024-01-01",
                                     end_date=contract["data_end_date"])
    valuations = portfolio_valuation_dates(schedule)
    complete = [item for item in schedule if item.label_complete]
    overlaps = [{"signal_date": str(item.signal_date), "label_exit_date": str(item.exit_date),
                 "next_entry_date": str(following.entry_date),
                 "portfolio_valuation_date": str(valuations[item.signal_date])}
                for item, following in zip(complete, complete[1:])
                if item.exit_date >= following.entry_date]
    rows = [{**asdict(item), "label_complete": item.label_complete,
             "portfolio_valuation_date": valuations.get(item.signal_date)} for item in schedule]
    with (output / "market_calendar.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "calendar_prepared_membership_pending",
        "database": contract["database"],
        "raw_source_hash": contract["raw_source_hash"],
        "reconstructed_source_hash": contract["reconstructed_source_hash"],
        "calendar_requested_start": "2024-01-01",
        "calendar_requested_end": contract["data_end_date"],
        "signal_weeks": len(schedule),
        "complete_five_session_weeks": sum(item.label_complete for item in schedule),
        "last_signal_date": str(schedule[-1].signal_date),
        "last_complete_signal_date": str(max(item.signal_date for item in schedule if item.label_complete)),
        "research_interval_finalized": False, "backtest_performed": False,
        "label_and_next_execution_overlaps": len(overlaps),
        "overlap_cases": overlaps,
        "portfolio_valuation_rule": "next_signal_close_terminal_fifth_session_close",
        "limitations": ["Calendar coverage is not historical membership or model-time eligibility.",
                        "Incomplete terminal labels are marked, not silently assigned zero returns."]}
    write_json(output / "preparation_status.json", summary)
    if args.probe_sources:
        write_json(output / "membership_source_probe.json", probe_sources(ROOT))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
