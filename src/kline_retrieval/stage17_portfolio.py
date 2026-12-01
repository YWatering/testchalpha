"""Stage-seventeen signal import without future-outcome eligibility filters."""

from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

from .stage15_portfolio import CostConfig, RawBar, simulate_portfolio
from .stage15_weekly import WeeklySchedule
from .stage17_membership import HistoricalUniverse


def portfolio_valuation_dates(schedule: tuple[WeeklySchedule, ...]) -> dict[date, date]:
    """Separate fixed-five-session labels from non-overlapping weekly NAV marks."""
    complete = sorted((item for item in schedule if item.label_complete),
                      key=lambda item: item.signal_date)
    if len({item.signal_date for item in complete}) != len(complete):
        raise ValueError("duplicate weekly signal dates")
    dates = {}
    for position, item in enumerate(complete):
        following = complete[position + 1] if position + 1 < len(complete) else None
        valuation = following.signal_date if following else item.exit_date
        if not item.signal_date < item.entry_date <= valuation:
            raise ValueError("invalid weekly signal, entry or valuation ordering")
        if following and not valuation < following.entry_date:
            raise ValueError("weekly NAV periods must not overlap the next execution")
        dates[item.signal_date] = valuation
    return dates


def load_signals(path: Path, schedule: tuple[WeeklySchedule, ...],
                 universe: HistoricalUniverse) -> tuple[dict[date, list[dict]], list[dict]]:
    calendar = {item.signal_date: item for item in schedule if item.label_complete}
    predictions: dict[date, list[dict]] = {session: [] for session in calendar}
    audit = []
    seen = set()
    membership = {session: {member.symbol: member for member in universe.members_on(session)}
                  for session in calendar}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            session = date.fromisoformat(row["signal_date"])
            if session not in calendar:
                continue
            key = (session, row["symbol"])
            if key in seen:
                raise ValueError(f"duplicate stock-week prediction: {key}")
            seen.add(key)
            member = membership[session].get(row["symbol"])
            if member is None:
                raise ValueError(f"prediction outside point-in-time CSI300 pool: {key}")
            week = calendar[session]
            reason = "eligible"
            if not member.eligible_for_entry(session, week.entry_date):
                reason = "known_removal_before_entry"
            elif row["status"] != "ok" or row.get("predicted_return") in (None, ""):
                reason = "missing_prediction"
            else:
                value = float(row["predicted_return"])
                if not math.isfinite(value):
                    raise ValueError(f"nonfinite prediction: {key}")
                strength = row.get("signal_strength")
                if strength not in (None, "") and not math.isfinite(float(strength)):
                    raise ValueError(f"nonfinite signal strength: {key}")
                predictions[session].append({
                    "symbol": row["symbol"], "signal_date": session,
                    "entry_date": week.entry_date, "exit_date": week.exit_date,
                    "predicted_return": value,
                    "signal_strength": float(strength) if strength not in (None, "") else None,
                })
            audit.append({"signal_date": session.isoformat(), "symbol": row["symbol"],
                          "status": reason})
    # Missing predictions remain explicit; a week with zero predictions must not disappear.
    for session in calendar:
        for member in membership[session].values():
            if (session, member.symbol) not in seen:
                audit.append({"signal_date": session.isoformat(), "symbol": member.symbol,
                              "status": "missing_prediction_row"})
    return predictions, audit


def simulate_stage17(predictions: dict[date, list[dict]], schedule: tuple[WeeklySchedule, ...],
                     bars: dict[tuple[str, date], RawBar], boards: dict[str, str],
                     market_dates: tuple[date, ...], *, threshold: float,
                     initial_capital: float = 1_000_000.0, max_position_weight: float = 0.10,
                     max_total_weight: float = 1.0, costs: CostConfig = CostConfig()) -> dict:
    calendar = {item.signal_date: (item.entry_date, item.exit_date)
                for item in schedule if item.label_complete}
    valuations = portfolio_valuation_dates(schedule)
    sessions = set(market_dates)
    for signal, (entry, label_exit) in calendar.items():
        if not {signal, entry, label_exit, valuations[signal]} <= sessions:
            raise ValueError("weekly calendar dates missing from the market calendar")
    if set(predictions) != set(calendar):
        raise ValueError("all complete calendar weeks must be present, including empty weeks")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    for session, rows in predictions.items():
        if any(row["signal_date"] != session for row in rows):
            raise ValueError("prediction signal dates disagree with the market schedule")
        if len({row["symbol"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate stock-week prediction: {session}")
        if any(not math.isfinite(float(row["predicted_return"])) for row in rows):
            raise ValueError("predicted return must be finite")
    result = simulate_portfolio(
        predictions, bars, boards, market_dates, threshold=threshold,
        min_signal_strength=None, initial_capital=initial_capital, costs=costs,
        max_position_weight=max_position_weight, max_total_weight=max_total_weight,
        open_only_execution=True, weekly_schedule=calendar,
        valuation_dates=valuations,
    )
    result["parameters"]["valuation_rule"] = "next_signal_close_terminal_fifth_session_close"
    result["parameters"]["prediction_label"] = "next_open_to_fifth_session_close"
    return result
