import csv
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_events import (
    audit_candidate_pool, effective_session, parse_excel_rows, parse_pdf_text, read_evidence,
    rollback, validate_pairs,
)
from kline_retrieval.stage17_sources import OfficialEvidenceCollector, announcement_candidate, describe_detail


def pair(outgoing="000001", incoming="000002"):
    return dict(out_symbol=outgoing, out_name="synthetic outgoing",
                in_symbol=incoming, in_name="synthetic incoming")


class Stage17SourceTests(unittest.TestCase):
    def test_candidates_and_date_only_semantics(self):
        self.assertTrue(announcement_candidate("关于沪深 300指数样本调整"))
        self.assertTrue(announcement_candidate("关于证券退市的公告"))
        self.assertFalse(announcement_candidate("关于调整三板做市样本的公告"))
        record = describe_detail(dict(content="<p>于2025 年 6 月13 日收市后生效。</p>",
                                      publishDate="2025-05-30"))
        self.assertEqual(record["effective_after_close"], "2025-06-13")
        self.assertFalse(record["membership_verified"])
        contingent = describe_detail(dict(content="自相关证券退市日起调整。", publishDate="2025-02-06"))
        self.assertTrue(contingent["contingent_effective_date"])
        self.assertIsNone(contingent["effective_after_close"])

    def test_cached_evidence_integrity_and_payload_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = OfficialEvidenceCollector(Path(directory), pause=0)
            collector.session = Mock()
            response = collector.session.request.return_value
            response.content = b'{"synthetic": true}'
            first, proof = collector.fetch("test.json", "https://www.csindex.com.cn/test", payload={"scope": 1})
            second, _ = collector.fetch("test.json", "https://www.csindex.com.cn/test", payload={"scope": 1})
            self.assertEqual(first, second)
            self.assertEqual(collector.session.request.call_count, 1)
            self.assertEqual(read_evidence(Path(directory), proof).read_bytes(), first)
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                collector.fetch("test.json", "https://www.csindex.com.cn/test", payload={"scope": 2})
            path = Path(directory) / proof["local_file"]
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_evidence(Path(directory), proof)
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                collector.fetch("test.json", "https://www.csindex.com.cn/test", payload={"scope": 1})

    def test_evidence_cannot_escape_raw_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "outside"):
                read_evidence(Path(directory), {"local_file": "../../outside"})

    def test_empty_or_unordered_catalog_is_not_complete(self):
        for items, message in (([], "empty catalog"),
                               ([{"publishDate": "2023-01-01"}, {"publishDate": "2024-01-01"}], "ordering")):
            with self.subTest(items=items), tempfile.TemporaryDirectory() as directory:
                collector = OfficialEvidenceCollector(Path(directory), pause=0)
                collector.fetch = Mock(return_value=(json.dumps(dict(code=200, success=True, data=items)).encode(), {}))
                with self.assertRaisesRegex(ValueError, message):
                    collector.collect(start_date=date(2024, 1, 1))

    def test_pagination_must_reach_before_start_not_just_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = OfficialEvidenceCollector(Path(directory), pause=0)
            collector.fetch = Mock(return_value=(json.dumps(dict(code=200, success=True,
                data=[dict(publishDate="2024-01-01", title="synthetic", id=1)])).encode(), {}))
            with self.assertRaisesRegex(ValueError, "historical boundary"):
                collector.collect(start_date=date(2024, 1, 1), max_pages=1)

    def test_pdf_parser_stops_before_other_index(self):
        text = ("附件\n沪深300指数样本调整名单：\n调出名单 调入名单\n证券代码 证券名称 证券代码 证券名称\n"
                "000001 合成甲 000002 合成乙\n中证500指数样本调整名单：\n"
                "000003 合成丙 000004 合成丁\n")
        parsed = parse_pdf_text(text, 1)
        self.assertEqual(parsed[0]["in_symbol"], "000002")
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            parse_pdf_text(text, 2)
        with self.assertRaisesRegex(ValueError, "column order"):
            parse_pdf_text(text.replace("调出名单 调入名单", "调入名单 调出名单"), 1)
        with self.assertRaisesRegex(ValueError, "unparsed"):
            parse_pdf_text(text.replace("000001 合成甲 000002 合成乙", "000001 合成甲"), 1)

    def test_excel_supports_multiple_column_groups_without_losing_zeroes(self):
        rows = [["指数代码", "指数简称", "调出", "", "", "", "调入", "", "", ""],
                ["", "", "证券代码", "证券简称", "证券代码", "证券简称", "证券代码", "证券简称", "证券代码", "证券简称"],
                ["000300", "沪深300", "000001", "甲", "-", "-", "000002", "乙", "-", "-"],
                ["000905", "中证500", "000003", "丙", "-", "-", "000004", "丁", "-", "-"]]
        parsed = parse_excel_rows(rows)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["in_symbol"], "000002")
        rows[2][2] = "1"
        with self.assertRaisesRegex(ValueError, "invalid security code"):
            parse_excel_rows(rows)

    def test_pairs_reject_duplicates_overlaps_and_empty(self):
        for pairs in ([], [pair(), pair()], [pair("000001", "000001")]):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                validate_pairs(pairs)

    def test_after_close_is_next_session_and_future_never_applied(self):
        sessions = [date(2024, 1, 5), date(2024, 1, 8), date(2024, 1, 9)]
        event = dict(effective_after_close="2024-01-05", contingent_effective_date=False,
                     publish_date="2024-01-04")
        self.assertEqual(effective_session(event, [pair()], sessions, {}), date(2024, 1, 8))
        event["effective_after_close"] = "2024-01-19"
        self.assertIsNone(effective_session(event, [pair()], sessions, {}))

    def test_contingent_date_needs_official_evidence_not_last_price(self):
        event = dict(effective_after_close=None, contingent_effective_date=True,
                     publish_date="2024-01-04")
        sessions = [date(2024, 1, 5), date(2024, 1, 8)]
        with self.assertRaisesRegex(ValueError, "official delisting date"):
            effective_session(event, [pair()], sessions, {})
        self.assertEqual(effective_session(event, [pair()], sessions,
                                          {"000001": date(2024, 1, 8)}), date(2024, 1, 8))

    def test_reverse_replay_preserves_members_and_rejects_inconsistent_anchor(self):
        events = [dict(id=1, effective_from="2024-01-08", pairs=[pair()]),
                  dict(id=2, effective_from=None, pairs=[pair("000002", "000003")])]
        baseline, trace = rollback({"000002": "synthetic"}, events, start=date(2024, 1, 5),
                                   anchor_date=date(2024, 1, 9), expected=1)
        self.assertEqual(set(baseline), {"000001"})
        self.assertEqual(len(trace), 1)
        with self.assertRaisesRegex(ValueError, "membership mismatch"):
            rollback({"000003": "synthetic"}, events, start=date(2024, 1, 5),
                     anchor_date=date(2024, 1, 9), expected=1)

    def test_candidate_pool_keeps_missing_members_and_does_not_become_verified(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            research = root / "research/stage17"
            research.mkdir(parents=True)
            raw = root / "data/raw/stage17"
            raw.mkdir(parents=True)
            anchor = raw / "synthetic.xlsx"
            pd.DataFrame([["20240115", "000300", "synthetic", "synthetic", f"{i:06d}",
                           "synthetic", "synthetic", "synthetic", "synthetic"]
                          for i in range(2, 302)]).to_excel(anchor, index=False)
            proof = {"source": "csindex_official_snapshot", "local_file": str(anchor.relative_to(root)),
                     "sha256": hashlib.sha256(anchor.read_bytes()).hexdigest()}
            (research / "membership_source_probe.json").write_text(json.dumps({"sources": [proof]}))
            (research / "input_contract.json").write_text(json.dumps({
                "database": "synthetic.sqlite3", "raw_source_hash": "synthetic-raw",
                "reconstructed_source_hash": "synthetic-reconstructed", "price_basis": "synthetic"}))
            (research / "market_calendar.csv").write_text(
                "signal_date,entry_date\n2024-01-05,2024-01-08\n2024-01-12,2024-01-15\n")
            with sqlite3.connect(root / "synthetic.sqlite3") as conn:
                conn.execute("CREATE TABLE dataset_meta (key TEXT, value TEXT)")
                conn.executemany("INSERT INTO dataset_meta VALUES (?,?)", [
                    ("source_hash", "synthetic-raw"), ("reconstructed_source_hash", "synthetic-reconstructed"),
                    ("price_basis", "synthetic")])
                conn.execute("CREATE TABLE daily_bars (symbol TEXT, date TEXT, reconstructed_open REAL, "
                             "reconstructed_high REAL, reconstructed_low REAL, reconstructed_close REAL)")
                conn.execute("INSERT INTO daily_bars VALUES ('000001','2024-01-05',1,1,1,1)")
            ledger = {"events": [dict(id=1, effective_from="2024-01-08", effective_after_close="2024-01-05",
                      announced_at_conservative="2024-01-04T23:59:59+08:00",
                      pairs=[pair("000001", "000301")])]}
            report = audit_candidate_pool(root, ledger)
            self.assertFalse(report["historical_pool_accepted"])
            self.assertFalse(report["backtest_performed"])
            self.assertEqual(report["unique_historical_symbols"], 301)
            self.assertEqual(report["stock_week_rows"], 600)
            self.assertEqual(report["missing_raw_signal_stock_weeks"], 599)
            self.assertEqual(report["insufficient_400_history_stock_weeks"], 600)
            with (root / report["weekly_pool_file"]).open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            first = next(row for row in rows if row["symbol"] == "000001")
            self.assertEqual(first["eligible_for_entry"], "False")
            self.assertTrue(any(row["symbol"] == "000301" and row["signal_date"] == "2024-01-12"
                                for row in rows))
            with sqlite3.connect(root / "synthetic.sqlite3") as conn:
                conn.execute("UPDATE dataset_meta SET value='changed' WHERE key='source_hash'")
            with self.assertRaisesRegex(ValueError, "pinned Stage16"):
                audit_candidate_pool(root, ledger)


if __name__ == "__main__":
    unittest.main()
