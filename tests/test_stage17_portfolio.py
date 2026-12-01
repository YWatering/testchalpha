import csv
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage15_portfolio import CostConfig, RawBar
from kline_retrieval.stage15_weekly import WeeklySchedule
from kline_retrieval.stage17_membership import HistoricalUniverse, MemberInterval
from kline_retrieval.stage17_portfolio import (
    load_signals, portfolio_valuation_dates, simulate_stage17,
)

SIGNAL = date(2024, 1, 5)
ENTRY = date(2024, 1, 8)
EXIT = date(2024, 1, 12)
WEEK = WeeklySchedule(1, 2024, 1, SIGNAL, ENTRY, EXIT)
ZERO_COSTS = CostConfig(0, 0, 0, 0, 100)


def prediction(symbol, value=0.02, signal=SIGNAL, entry=ENTRY, exit_date=EXIT):
    return dict(symbol=symbol, signal_date=signal, entry_date=entry, exit_date=exit_date,
                predicted_return=value, signal_strength=None)


def flat_bar(symbol, session, price=10, previous=10):
    return RawBar(symbol, session, price, price, price, price, previous)


class Stage17PortfolioTests(unittest.TestCase):
    def run_flat(self, count, *, total=1.0, costs=ZERO_COSTS):
        symbols = [str(i + 1).zfill(6) for i in range(count)]
        bars = {(symbol, session): flat_bar(symbol, session)
                for symbol in symbols for session in (ENTRY, EXIT)}
        return simulate_stage17(
            {SIGNAL: [prediction(symbol) for symbol in symbols]}, (WEEK,), bars,
            {symbol: "MAIN" for symbol in symbols}, (SIGNAL, ENTRY, EXIT),
            threshold=0.01, max_total_weight=total, costs=costs,
        )

    def test_zero_one_and_many_signals_respect_caps_and_keep_cash(self):
        for count in (0, 1, 2, 3, 5, 10, 20):
            with self.subTest(count=count):
                result = self.run_flat(count)
                week = result["weekly"][0]
                target = min(count * 0.1, 1)
                self.assertAlmostEqual(week["target_total_weight"], target)
                self.assertAlmostEqual(week["cash_end"], 1_000_000 * (1 - target))
                self.assertLessEqual(week["max_end_position_weight"], 0.1 + 1e-12)
                self.assertEqual(week["selected_count"], count)

    def test_total_limit_can_keep_ten_percent_cash(self):
        result = self.run_flat(20, total=0.9)
        self.assertAlmostEqual(result["weekly"][0]["cash_end"], 100_000)
        self.assertAlmostEqual(result["weekly"][0]["post_trade_total_weight"], 0.9)

    def test_costs_never_create_negative_cash(self):
        result = self.run_flat(20, costs=CostConfig())
        self.assertGreaterEqual(result["weekly"][0]["cash_end"], 0)
        self.assertGreater(result["weekly"][0]["transaction_cost"], 0)

    def test_unfilled_budget_not_redistributed(self):
        bars = {("000001", ENTRY): flat_bar("000001", ENTRY, 11, 10),
                ("000001", EXIT): flat_bar("000001", EXIT, 11, 11),
                ("000002", ENTRY): flat_bar("000002", ENTRY),
                ("000002", EXIT): flat_bar("000002", EXIT)}
        result = simulate_stage17({SIGNAL: [prediction("000001"), prediction("000002")]},
                                 (WEEK,), bars, {"000001": "MAIN", "000002": "MAIN"},
                                 (SIGNAL, ENTRY, EXIT), threshold=0.01, costs=ZERO_COSTS)
        self.assertEqual(result["weekly"][0]["selected_count"], 2)
        self.assertEqual(result["weekly"][0]["cash_end"], 900_000)

    def test_locked_old_position_consumes_total_budget(self):
        next_entry = date(2024, 1, 15)
        next_exit = date(2024, 1, 19)
        second = WeeklySchedule(2, 2024, 2, EXIT, next_entry, next_exit)
        bars = {("000001", ENTRY): flat_bar("000001", ENTRY),
                ("000001", EXIT): flat_bar("000001", EXIT),
                ("000001", next_entry): flat_bar("000001", next_entry, 9, 10),
                ("000001", next_exit): flat_bar("000001", next_exit, 9, 9),
                ("000002", next_entry): flat_bar("000002", next_entry),
                ("000002", next_exit): flat_bar("000002", next_exit)}
        result = simulate_stage17({SIGNAL: [prediction("000001")],
                                  EXIT: [prediction("000002", signal=EXIT, entry=next_entry,
                                                    exit_date=next_exit)]},
                                 (WEEK, second), bars, {"000001": "MAIN", "000002": "MAIN"},
                                 (SIGNAL, ENTRY, EXIT, next_entry, next_exit),
                                 threshold=0.01, costs=ZERO_COSTS, max_total_weight=0.1)
        week = result["weekly"][1]
        self.assertLessEqual(week["post_trade_exposure_on_pre_equity"], 0.1 + 1e-12)
        self.assertTrue(any(trade.reason == "total_weight_budget" for trade in result["trades"]))
        self.assertTrue(any(trade.reason == "opening_limit_down" for trade in result["trades"]))

    def test_open_limit_check_does_not_use_future_daily_range(self):
        bars = {("000001", ENTRY): RawBar("000001", ENTRY, 11, 12, 9, 10, 10),
                ("000001", EXIT): flat_bar("000001", EXIT)}
        result = simulate_stage17({SIGNAL: [prediction("000001")]}, (WEEK,), bars,
                                 {"000001": "MAIN"}, (SIGNAL, ENTRY, EXIT),
                                 threshold=0.01, costs=ZERO_COSTS)
        self.assertEqual(result["weekly"][0]["cash_end"], 1_000_000)
        self.assertEqual(result["trades"][0].reason, "opening_limit_up")

    def test_empty_week_is_preserved_and_sells_existing_position(self):
        next_entry, next_exit = date(2024, 1, 15), date(2024, 1, 19)
        second = WeeklySchedule(2, 2024, 2, EXIT, next_entry, next_exit)
        bars = {("000001", session): flat_bar("000001", session)
                for session in (ENTRY, EXIT, next_entry, next_exit)}
        result = simulate_stage17({SIGNAL: [prediction("000001")], EXIT: []},
                                 (WEEK, second), bars, {"000001": "MAIN"},
                                 (SIGNAL, ENTRY, EXIT, next_entry, next_exit),
                                 threshold=0.01, costs=ZERO_COSTS)
        self.assertEqual(len(result["weekly"]), 2)
        self.assertEqual(result["weekly"][1]["selected_count"], 0)
        self.assertEqual(result["weekly"][1]["holding_count"], 0)

    def test_load_signals_does_not_filter_on_future_actual_status(self):
        universe = HistoricalUniverse((MemberInterval(
            "000001", "fixture", "SZSE", date(2023, 1, 1), None,
            datetime.fromisoformat("2022-12-01T12:00:00+08:00"), None, "synthetic-test-only"),),
            coverage_start=SIGNAL, coverage_end=EXIT, expected_members=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signals.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["symbol", "signal_date", "status",
                                                           "predicted_return", "actual_status"])
                writer.writeheader()
                writer.writerow(dict(symbol="000001", signal_date=str(SIGNAL), status="ok",
                                     predicted_return="0.01", actual_status="missing_exit_bar"))
            signals, audit = load_signals(path, (WEEK,), universe)
            self.assertEqual(len(signals[SIGNAL]), 1)
            self.assertEqual(audit[0]["status"], "eligible")
            path.write_text("symbol,signal_date,status,predicted_return\n")
            signals, audit = load_signals(path, (WEEK,), universe)
            self.assertEqual(signals[SIGNAL], [])
            self.assertEqual(audit[0]["status"], "missing_prediction_row")

    def test_inclusive_threshold(self):
        bars = {("000001", session): flat_bar("000001", session) for session in (ENTRY, EXIT)}
        result = simulate_stage17({SIGNAL: [prediction("000001", 0.01)]}, (WEEK,), bars,
                                 {"000001": "MAIN"}, (SIGNAL, ENTRY, EXIT), threshold=0.01,
                                 costs=ZERO_COSTS)
        self.assertEqual(result["weekly"][0]["selected_count"], 1)

    def test_holiday_five_day_labels_do_not_overlap_weekly_nav(self):
        holiday_signal, next_entry = date(2024, 1, 10), date(2024, 1, 11)
        next_exit = date(2024, 1, 17)
        second = WeeklySchedule(2, 2024, 2, holiday_signal, next_entry, next_exit)
        schedule = (WEEK, second)
        bars = {("000001", session): flat_bar("000001", session, price, price)
                for session, price in ((ENTRY, 10), (holiday_signal, 11),
                                       (next_entry, 11), (EXIT, 100), (next_exit, 11))}
        result = simulate_stage17(
            {SIGNAL: [prediction("000001")], holiday_signal: []}, schedule, bars,
            {"000001": "MAIN"}, (SIGNAL, ENTRY, holiday_signal, next_entry, EXIT, next_exit),
            threshold=0.01, costs=ZERO_COSTS,
        )
        first, last = result["weekly"]
        self.assertEqual(first["exit_date"], str(holiday_signal))
        self.assertEqual(first["label_exit_date"], str(EXIT))
        self.assertEqual(first["end_value"], 1_010_000)
        self.assertEqual(last["start_value"], first["end_value"])
        self.assertEqual(last["end_value"], first["end_value"])
        self.assertEqual(last["net_return"], 0)

    def test_invalid_or_duplicate_calendar_rejected(self):
        invalid = WeeklySchedule(2, 2024, 2, SIGNAL, ENTRY, EXIT)
        with self.assertRaises(ValueError):
            portfolio_valuation_dates((WEEK, invalid))
        invalid = WeeklySchedule(2, 2024, 2, date(2024, 1, 6), ENTRY, EXIT)
        with self.assertRaises(ValueError):
            portfolio_valuation_dates((WEEK, invalid))

    def test_missing_week_duplicate_signal_and_invalid_caps_rejected(self):
        for signals, total in (({}, 1), ({SIGNAL: [prediction("000001")] * 2}, 1),
                               ({SIGNAL: []}, 0), ({SIGNAL: []}, float("nan"))):
            with self.subTest(total=total), self.assertRaises(ValueError):
                simulate_stage17(signals, (WEEK,), {}, {}, (SIGNAL, ENTRY, EXIT),
                                 threshold=0.01, max_total_weight=total)

    def test_missing_market_dates_and_mislabeled_signals_rejected(self):
        with self.assertRaisesRegex(ValueError, "dates missing"):
            simulate_stage17({SIGNAL: []}, (WEEK,), {}, {}, (SIGNAL, ENTRY), threshold=0.01)
        with self.assertRaisesRegex(ValueError, "signal dates disagree"):
            simulate_stage17({SIGNAL: [prediction("000001", signal=EXIT)]},
                             (WEEK,), {}, {}, (SIGNAL, ENTRY, EXIT), threshold=0.01)


if __name__ == "__main__":
    unittest.main()
