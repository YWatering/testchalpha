import csv
import sys
import tempfile
import unittest
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_membership import SHANGHAI
from kline_retrieval.stage17_membership_verification import (
    build_intervals, compare_candidate_pool, parse_official_xlsx, parse_yfiua_csv,
    replay_state, verify_snapshots, write_intervals,
)


def ledger():
    return {"events": [{
        "id": 1, "effective_from": "2024-06-03",
        "announced_at_conservative": "2024-05-24T23:59:59+08:00",
        "pairs": [{"out_symbol": "000001", "out_name": "甲",
                   "in_symbol": "600001", "in_name": "乙"}],
    }]}


class Stage17MembershipVerificationTests(unittest.TestCase):
    def test_archive_csv_and_replay(self):
        rows = ["Symbol,Name"] + [
            f"{i:06d}.{'SZ' if i < 300 else 'SS'},名称{i}" for i in range(1, 301)
        ]
        members = parse_yfiua_csv(("\n".join(rows) + "\n").encode())
        self.assertEqual(len(members), 300)
        state = replay_state(members, ledger(), baseline_date=date(2024, 1, 1),
                             as_of=date(2024, 6, 3))
        self.assertNotIn("000001", state)
        self.assertIn("600001", state)
        snapshot = {"snapshot_date": "2024-06-03", "members": state,
                    "source": "fixture", "commit_sha": "fixture"}
        self.assertTrue(verify_snapshots(members, ledger(), [snapshot],
                                        baseline_date=date(2024, 1, 1))[0]["exact_symbol_match"])
        bad = dict(snapshot, members=members)
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            verify_snapshots(members, ledger(), [bad], baseline_date=date(2024, 1, 1))

    def test_official_xlsx_requires_one_date_and_300_members(self):
        import pandas as pd

        rows = [["20240101", "000300", "沪深300", "CSI 300", f"{i:06d}",
                 "名称", "Name", "交易所", "Exchange"] for i in range(1, 301)]
        buffer = BytesIO()
        pd.DataFrame(rows, columns=list("abcdefghi")).to_excel(buffer, index=False)
        snapshot_date, members = parse_official_xlsx(buffer.getvalue())
        self.assertEqual(snapshot_date, date(2024, 1, 1))
        self.assertEqual(len(members), 300)

    def test_build_intervals_and_hash_guard_roundtrip(self):
        baseline = {f"{i:06d}": f"名称{i}" for i in range(1, 301)}
        records = build_intervals(
            baseline, ledger(), baseline_session=date(2024, 1, 2),
            baseline_announced_at=datetime(2024, 1, 1, 20, tzinfo=SHANGHAI),
            coverage_end=date(2024, 12, 31), baseline_source="fixture",
        )
        self.assertEqual(len(records), 301)
        outgoing = next(row for row in records if row.symbol == "000001")
        incoming = next(row for row in records if row.symbol == "600001")
        self.assertEqual(outgoing.effective_to, date(2024, 6, 3))
        self.assertEqual(incoming.effective_from, date(2024, 6, 3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intervals.csv"
            write_intervals(path, records)
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
            with path.open(encoding="utf-8-sig") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 301)

    def test_candidate_comparison_includes_entry_eligibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "candidate.csv", root / "formal.csv"
            header = "signal_date,entry_date,symbol,eligible_for_entry\n"
            first.write_text(header + "2024-01-05,2024-01-08,000001,True\n")
            second.write_text(header + "2024-01-05,2024-01-08,000001,True\n")
            self.assertTrue(compare_candidate_pool(first, second)["exact_match"])
            second.write_text(header + "2024-01-05,2024-01-08,000001,False\n")
            self.assertEqual(compare_candidate_pool(first, second)["eligibility_mismatches"], 1)
            first.write_text(header + "2024-01-05,,000001,False\n")
            second.write_text(header + "2024-01-05,,000001,None\n")
            self.assertTrue(compare_candidate_pool(first, second)["exact_match"])


if __name__ == "__main__":
    unittest.main()
