"""Synthetic first-allocation plans; no real return claims."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_allocation import allocation_preview


def fixture(count, selected):
    return [{"symbol": f"{i + 1:06}", "status": "preview_ok", "result": {
        "research": {"formal_backtest_allowed": False, "entry_qualification": "eligible", "eligible_for_entry": True},
        "statistics": {"5": {"weighted_mean": .01 if i < selected else -.01}},
    }} for i in range(count)]


class Stage17AllocationTests(unittest.TestCase):
    def test_zero_one_and_sparse_signals_leave_cash(self):
        for count in (0, 1, 2, 3, 5, 10, 20, 300):
            with self.subTest(count=count):
                result = allocation_preview(fixture(300, count), thresholds=[.01])
                plan = result["plans"][0]
                self.assertEqual(plan["selected_count"], count)
                self.assertAlmostEqual(plan["target_total_weight"], min(count * .1, 1))
                self.assertAlmostEqual(plan["target_cash"], 1_000_000 * (1 - min(count * .1, 1)))
                self.assertAlmostEqual(sum(row["target_amount"] for row in plan["members"]), plan["target_investment"])
                self.assertFalse(result["formal_backtest_performed"])

    def test_total_cap_and_threshold_grid_use_identical_predictions(self):
        result = allocation_preview(fixture(300, 20), thresholds=[0, .005, .01, .015, .02, .05], max_total_weight=.9)
        self.assertEqual([plan["selected_count"] for plan in result["plans"]], [20, 20, 20, 0, 0, 0])
        self.assertAlmostEqual(result["plans"][0]["target_cash"], 100_000)
        self.assertAlmostEqual(result["plans"][0]["single_target_weight"], .045)

    def test_missing_prediction_and_known_removal_are_not_zero_filled(self):
        rows = fixture(300, 3)
        rows[0] = {"symbol": "000001", "status": "query_unavailable", "reason": "synthetic missing data"}
        rows[1]["result"]["research"].update(entry_qualification="known_removal", eligible_for_entry=False)
        result = allocation_preview(rows, thresholds=[.005])
        self.assertEqual(result["valid_predictions"], 299)
        self.assertEqual(len(result["unavailable_predictions"]), 1)
        self.assertEqual(result["plans"][0]["selected_count"], 1)
        self.assertEqual(result["plans"][0]["target_cash"], 900_000)
        self.assertIsNone(result["plans"][0]["members"][0]["predicted_return"])

    def test_pending_execution_calendar_is_distinct_from_removal(self):
        rows = fixture(300, 1)
        rows[0]["result"]["research"].update(entry_qualification="pending_market_calendar", eligible_for_entry=None)
        result = allocation_preview(rows, thresholds=[.005])
        self.assertEqual(result["valid_predictions"], 300)
        self.assertEqual(result["entry_exclusions"][0]["reason"], "pending_market_calendar")
        self.assertEqual(result["plans"][0]["selected_count"], 0)

    def test_incomplete_pool_nonfinite_and_inconsistent_qualification_refused(self):
        rows = fixture(300, 1)
        for wrong in (rows[:64], rows[:-1] + [rows[0]]):
            with self.assertRaisesRegex(ValueError, "全部成员"):
                allocation_preview(wrong, thresholds=[.01])
        for changes in ({"statistics": {"5": {"weighted_mean": float("nan")}}},
                        {"research": {"formal_backtest_allowed": False, "entry_qualification": "eligible", "eligible_for_entry": False}}):
            altered = copy.deepcopy(rows)
            altered[0]["result"].update(changes)
            with self.assertRaises(ValueError):
                allocation_preview(altered, thresholds=[.01])
        for options in ({"thresholds": []}, {"thresholds": [float("nan")]},
                        {"thresholds": [.01, .01]}, {"thresholds": [.01], "max_total_weight": 1.1}):
            with self.assertRaises(ValueError):
                allocation_preview(rows, **options)


if __name__ == "__main__":
    unittest.main()
