"""Summarize price/return consistency without exporting daily market rows."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from verify_stage16_indexes import connect_readonly


def diagnose(database: Path) -> dict:
    totals = {
        "rows": 0, "return_comparisons": 0, "return_gap_over_1bp": 0,
        "pre_close_differs_from_previous_raw_close": 0,
        "gap_with_changed_pre_close": 0, "gap_without_changed_pre_close": 0,
        "gap_at_first_available_row": 0, "recurrence_comparisons": 0,
        "invalid_return_rows": 0, "invalid_raw_price_rows": 0,
        "invalid_reconstructed_price_rows": 0,
        "recurrence_failures": 0, "scale_identity_failures": 0,
        "extreme_scale_rows": 0, "extreme_rows_with_valid_recurrence": 0,
    }
    extremes = []
    with closing(connect_readonly(database)) as connection:
        metadata = dict(connection.execute("SELECT key,value FROM dataset_meta"))
        symbols = [row[0] for row in connection.execute("SELECT DISTINCT symbol FROM daily_bars ORDER BY symbol")]
        for symbol in symbols:
            previous = None
            extreme_dates = []
            extreme_scales = []
            for day, close, rate, pre_close, reconstructed in connection.execute(
                "SELECT date,close,return_rate,pre_close,reconstructed_close "
                "FROM daily_bars WHERE symbol=? ORDER BY date", (symbol,),
            ):
                totals["rows"] += 1
                valid_rate = rate is not None and math.isfinite(rate) and rate > -1
                valid_close = close is not None and math.isfinite(close) and close > 0
                valid_reconstructed = reconstructed is not None and math.isfinite(reconstructed) and reconstructed > 0
                totals["invalid_return_rows"] += not valid_rate
                totals["invalid_raw_price_rows"] += not valid_close
                totals["invalid_reconstructed_price_rows"] += not valid_reconstructed
                scale = reconstructed / close if valid_close and valid_reconstructed else None
                extreme = scale is not None and (scale < 0.1 or scale > 10)
                recurrence_ok = False
                if valid_rate and valid_close and pre_close is not None and pre_close > 0 and math.isfinite(pre_close):
                    totals["return_comparisons"] += 1
                    gap = abs(rate - (close / pre_close - 1)) > 0.0001
                    totals["return_gap_over_1bp"] += gap
                    if previous is not None:
                        changed = not math.isclose(pre_close, previous[0], rel_tol=1e-9, abs_tol=1e-9)
                        totals["pre_close_differs_from_previous_raw_close"] += changed
                        totals["gap_with_changed_pre_close"] += gap and changed
                        totals["gap_without_changed_pre_close"] += gap and not changed
                    else:
                        totals["gap_at_first_available_row"] += gap
                if previous is not None and valid_rate and valid_close and valid_reconstructed:
                    totals["recurrence_comparisons"] += 1
                    previous_close, previous_reconstructed = previous
                    recurrence_ok = math.isclose(
                        reconstructed, previous_reconstructed * (1 + rate), rel_tol=1e-10, abs_tol=1e-10,
                    )
                    totals["recurrence_failures"] += not recurrence_ok
                    # A scale change follows the return/raw-price ratio identity; it
                    # does not by itself prove a split, dividend, or source error.
                    if previous_close > 0 and previous_reconstructed > 0:
                        implied = (previous_reconstructed / previous_close) * (1 + rate) / (close / previous_close)
                        totals["scale_identity_failures"] += not math.isclose(scale, implied, rel_tol=1e-10, abs_tol=1e-10)
                if extreme:
                    totals["extreme_scale_rows"] += 1
                    totals["extreme_rows_with_valid_recurrence"] += recurrence_ok
                    extreme_dates.append(day)
                    extreme_scales.append(scale)
                previous = (close, reconstructed) if valid_close and valid_reconstructed else None
            if extreme_dates:
                extremes.append({"symbol": symbol, "count": len(extreme_dates),
                                 "start_date": min(extreme_dates), "end_date": max(extreme_dates),
                                 "scale_min": min(extreme_scales), "scale_max": max(extreme_scales)})
    return {
        "format": "stage16-price-diagnostics-v1", "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_hash": metadata["reconstructed_source_hash"], "raw_source_hash": metadata["source_hash"],
        "symbol_count": len(symbols), "counts": totals, "extreme_scale_symbols": extremes,
        "comparison_tolerance": {"return_gap_decimal": 0.0001, "recurrence_relative": 1e-10},
        "limitations": [
            "A discrepancy is not proof of a corporate action or incorrect return data.",
            "Bundled short field descriptions do not provide the detailed return formula or point-in-time ST history.",
            "This report checks numerical consistency, not source semantics or investment validity.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("tmp/stage16_candidate.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("research/stage16/price_diagnostics.json"))
    args = parser.parse_args()
    result = diagnose(args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
