import csv
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_membership import HistoricalUniverse, MemberInterval, load_universe


def member(symbol="000001", **changes):
    row = MemberInterval(
        symbol=symbol, name="fixture", exchange="SZSE", effective_from=date(2023, 1, 1),
        effective_to=None, announced_at=datetime.fromisoformat("2022-12-01T12:00:00+08:00"),
        removal_announced_at=None, source="synthetic-test-only",
    )
    return replace(row, **changes)


class Stage17MembershipTests(unittest.TestCase):
    def universe(self, records):
        return HistoricalUniverse(records, coverage_start=date(2024, 1, 1),
                                  coverage_end=date(2024, 12, 31), expected_members=1)

    def test_effective_interval_is_left_closed_right_open(self):
        outgoing = member(effective_to=date(2024, 1, 8), removal_announced_at=
                          datetime.fromisoformat("2024-01-04T12:00:00+08:00"))
        incoming = member("000002", effective_from=date(2024, 1, 8), announced_at=
                          datetime.fromisoformat("2024-01-04T12:00:00+08:00"))
        universe = self.universe((outgoing, incoming))
        self.assertEqual(universe.members_on(date(2024, 1, 5)), (outgoing,))
        self.assertEqual(universe.members_on(date(2024, 1, 8)), (incoming,))
        self.assertFalse(incoming.active_on(date(2024, 1, 5)))
        self.assertFalse(outgoing.eligible_for_entry(date(2024, 1, 5), date(2024, 1, 8)))

    def test_announcement_after_signal_close_cannot_change_signal(self):
        row = member(effective_to=date(2024, 1, 8), removal_announced_at=
                     datetime.fromisoformat("2024-01-05T16:00:00+08:00"))
        self.assertTrue(row.eligible_for_entry(date(2024, 1, 5), date(2024, 1, 8)))

    def test_timezone_is_converted_for_cutoff(self):
        row = member(effective_to=date(2024, 1, 8), removal_announced_at=
                     datetime.fromisoformat("2024-01-05T06:59:00+00:00"))
        self.assertFalse(row.eligible_for_entry(date(2024, 1, 5), date(2024, 1, 8)))

    def test_membership_gap_is_an_error_not_smaller_official_pool(self):
        with self.assertRaisesRegex(ValueError, "expected 1 members, got 0"):
            self.universe((member(effective_from=date(2024, 6, 1)),)).members_on(date(2024, 1, 5))

    def test_outside_coverage_not_forward_filled(self):
        with self.assertRaisesRegex(ValueError, "coverage unavailable"):
            self.universe((member(),)).members_on(date(2025, 1, 3))

    def test_overlapping_intervals_rejected_but_reentry_allowed(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.universe((member(), member(effective_from=date(2024, 6, 1))))
        outgoing = member(effective_to=date(2024, 1, 8), removal_announced_at=
                          datetime.fromisoformat("2024-01-04T12:00:00+08:00"))
        reentry = member(effective_from=date(2024, 6, 1))
        self.assertEqual(len(self.universe((outgoing, reentry)).records), 2)

    def test_invalid_codes_timezone_and_late_announcements_rejected(self):
        for changes in ({"symbol": "1"}, {"symbol": "１２３４５６"}, {"exchange": "BSE"},
                        {"source": ""}, {"announced_at": datetime(2022, 1, 1)},
                        {"announced_at": datetime.fromisoformat("2023-01-02T12:00:00+08:00")},
                        {"effective_to": date(2024, 1, 8)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                member(**changes)

    def test_current_snapshot_cannot_be_loaded_as_verified_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provenance = root / "provenance.json"
            provenance.write_text(json.dumps({"status": "current_snapshot"}))
            with self.assertRaisesRegex(ValueError, "not verified"):
                load_universe(root / "missing.csv", provenance)

    def test_verified_history_roundtrip_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intervals = root / "intervals.csv"
            with intervals.open("w", newline="") as handle:
                fields = ["index_code", "symbol", "name", "exchange", "effective_from",
                          "effective_to", "announced_at", "removal_announced_at", "source"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for i in range(300):
                    writer.writerow(dict(index_code="000300", symbol=f"{i + 1:06d}",
                                         name="synthetic", exchange="SZSE",
                                         effective_from="2023-01-01", effective_to="",
                                         announced_at="2022-12-01T12:00:00+08:00",
                                         removal_announced_at="", source="synthetic-test-only"))
            provenance = root / "provenance.json"
            provenance.write_text(json.dumps({
                "format": "stage17-membership-provenance-v1", "index_code": "000300",
                "status": "verified_historical_intervals", "baseline_verified": True,
                "regular_and_temporary_changes_verified": True,
                "source_evidence": ["synthetic-test-only"], "coverage_start": "2024-01-01",
                "coverage_end": "2024-12-31",
                "intervals_sha256": hashlib.sha256(intervals.read_bytes()).hexdigest(),
            }))
            universe = load_universe(intervals, provenance)
            self.assertEqual(len(universe.members_on(date(2024, 1, 5))), 300)
            spec = importlib.util.spec_from_file_location(
                "stage17_membership_script", ROOT / "scripts/prepare_stage17_membership.py")
            script = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(script)
            calendar = root / "calendar.csv"
            calendar.write_text("signal_date,entry_date\n2024-01-05,2024-01-08\n")
            args = ["--intervals", str(intervals), "--provenance", str(provenance),
                    "--calendar", str(calendar), "--output-dir", str(root / "out")]
            self.assertEqual(script.main(args), 0)
            coverage = json.loads((root / "out/coverage.json").read_text())
            self.assertEqual(coverage["stock_week_rows"], 300)
            self.assertFalse(coverage["backtest_performed"])
            with intervals.open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_universe(intervals, provenance)

    def test_unverified_template_fails_without_creating_results(self):
        spec = importlib.util.spec_from_file_location(
            "stage17_membership_script", ROOT / "scripts/prepare_stage17_membership.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not-created"
            self.assertEqual(script.main([
                "--intervals", str(ROOT / "research/stage17/membership_intervals.template.csv"),
                "--provenance", str(ROOT / "research/stage17/membership_provenance.template.json"),
                "--output-dir", str(output),
            ]), 1)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
