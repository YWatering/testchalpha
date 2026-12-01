"""Validate historical membership evidence and materialize the weekly CSI300 pool."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_membership import load_universe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--calendar", type=Path,
                        default=ROOT / "research/stage17/market_calendar.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/stage17/membership")
    args = parser.parse_args(argv)
    try:
        protected = {path.resolve() for path in (args.intervals, args.provenance, args.calendar)}
        outputs = [args.output_dir / name for name in ("weekly_pool.csv", "coverage.json")]
        if any(path.resolve() in protected for path in outputs):
            raise ValueError("membership output cannot overwrite an input")
        universe = load_universe(args.intervals, args.provenance)
        with args.calendar.open(encoding="utf-8-sig", newline="") as handle:
            calendar = list(csv.DictReader(handle))
        if not calendar:
            raise ValueError("empty market calendar")
        rows, coverage, seen = [], [], set()
        for week in calendar:
            signal = date.fromisoformat(week["signal_date"])
            if signal in seen:
                raise ValueError(f"duplicate calendar signal: {signal}")
            seen.add(signal)
            entry = date.fromisoformat(week["entry_date"]) if week["entry_date"] else None
            members = universe.members_on(signal)
            eligible = 0
            for member in members:
                permitted = member.eligible_for_entry(signal, entry) if entry else None
                eligible += permitted is True
                rows.append({"signal_date": signal.isoformat(), "symbol": member.symbol,
                             "name": member.name, "exchange": member.exchange,
                             "effective_from": str(member.effective_from),
                             "effective_to": str(member.effective_to or ""),
                             "entry_date": str(entry or ""),
                             "eligible_for_entry": permitted,
                             "source": member.source})
            coverage.append({"signal_date": str(signal), "official_member_count": len(members),
                             "eligible_for_entry": eligible if entry else None})
        summary = {"format": "stage17-weekly-membership-v1", "weeks": len(coverage),
                   "stock_week_rows": len(rows), "coverage": coverage,
                   "market_data_and_prediction_coverage_checked": False,
                   "backtest_performed": False}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with outputs[0].open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[1].write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        print(f"historical membership preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"weekly pools: {len(coverage)}; stock-week rows: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
