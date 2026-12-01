"""Synthetic audit tests, never evidence of actual strategy performance."""

import copy
import hashlib
import json
import sqlite3
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kline_retrieval.config import ProjectConfig
from kline_retrieval.price_reconstruction import materialize_reconstructed_prices
from kline_retrieval.sqlite_store import write_snapshot
from kline_retrieval.stage17_audit import (
    audit_saved_training, coverage_rows, requested_index_keys, summarize_coverage,
)


class ModelAuditTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"source_hash": "old-synthetic-source", "model_version": "synthetic",
                         "cutoffs": {"train_last_date": "2023-12-29", "validation_last_date": "2024-12-31"},
                         "splits": {"train": [{"symbol": "000001", "date": "2023-12-29"}],
                                    "validation": [{"symbol": "000001", "date": "2024-12-31"}],
                                    "test": [{"symbol": "000001", "date": "2025-01-02"}]}}
        self.refresh()
        self.evaluation = {"source_hash": "old-synthetic-source", "queries": [{
            "query": {"symbol": "000001", "date": "2025-01-02"},
            "colproj": ["000001:2025-01-02", "000002:2025-01-03"],
            "cnn": ["000001:2024-01-01", "000002:2025-01-03"],
        }]}

    def refresh(self):
        digest = hashlib.sha256(json.dumps(self.manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.training = {"manifest_hash": digest, "model_version": "synthetic", "train_samples": 1,
                         "history": [{"epoch": 1, "loss": 1.0}]}
        self.payload = {**self.training, "source_hash": "old-synthetic-source", "training_config": {"epochs": 1}}

    def test_training_is_not_confused_with_validation_or_full_index_coverage(self):
        result = audit_saved_training(self.manifest, self.training, self.payload, self.evaluation)
        self.assertEqual(result["splits"]["train"]["last_date"], "2023-12-29")
        self.assertEqual(result["splits"]["validation"]["last_date"], "2024-12-31")
        self.assertEqual(result["splits"]["train"]["symbol_count"], 1)
        self.assertFalse(result["formal_time_qualification_accepted"])
        counts = result["old_evaluation"]["match_date_counts"]
        self.assertEqual(counts["colproj"]["same_or_later_date"], 2)
        self.assertEqual(counts["colproj"]["strictly_later_date"], 1)
        self.assertEqual(counts["cnn"]["same_or_later_date"], 1)
        self.assertFalse(result["old_evaluation"]["predictive_oos_evidence"])

    def test_tampered_history_manifest_source_and_boundaries_rejected(self):
        for field, value in (("manifest_hash", "changed"), ("history", []), ("source_hash", "changed")):
            payload = {**self.payload, field: value}
            with self.assertRaises(ValueError):
                audit_saved_training(self.manifest, self.training, payload, self.evaluation)
        self.manifest["splits"]["validation"] = copy.deepcopy(self.manifest["splits"]["train"])
        self.refresh()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            audit_saved_training(self.manifest, self.training, self.payload, self.evaluation)

    def test_epoch_count_and_train_count_rejected(self):
        self.payload["training_config"]["epochs"] = 2
        with self.assertRaisesRegex(ValueError, "epoch"):
            audit_saved_training(self.manifest, self.training, self.payload, self.evaluation)
        self.payload["training_config"]["epochs"] = 1
        self.training["train_samples"] = 2
        with self.assertRaisesRegex(ValueError, "count"):
            audit_saved_training(self.manifest, self.training, self.payload, self.evaluation)


class CoverageAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database = self.root / "market.sqlite3"
        days = [date(2024, 1, 1) + timedelta(days=i) for i in range(26)]
        self.days = [day for day in days if day.weekday() < 5]
        rows = [dict(symbol="000001", date=str(day), open=10, high=11, low=9,
                     close=10, volume=100, amount=1000, return_rate=0) for day in self.days]
        write_snapshot(self.database, rows, source_hash="synthetic", manifest={})
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE daily_bars SET return_rate=0,amount=1000")
        materialize_reconstructed_prices(self.database)
        self.config = ProjectConfig(monthly_period=2, weekly_period=1, daily_window=2)

    def pool(self, days):
        return [{"symbol": "000001", "signal_date": str(day), "eligible_for_entry": "False",
                 "membership_status": "reverse_derived_candidate_not_accepted"} for day in days]

    def test_rendering_needs_neither_future_label_nor_query_index_key(self):
        pool = self.pool([self.days[-1]])
        rows = list(coverage_rows(self.database, pool, {"colproj": set(), "cnn": set()}, config=self.config))
        row = rows[0]
        self.assertTrue(row["query_charts_valid"])
        self.assertFalse(row["query_future_label_available"])
        self.assertFalse(row["cnn_index_key_present"])
        self.assertEqual(row["entry_qualification"], "pending_market_calendar")
        summary = summarize_coverage(rows)
        self.assertEqual(summary["renderable_but_missing_both_index_keys"], 1)
        self.assertEqual(summary["query_features_can_be_built"], 1)

    def test_missing_history_member_and_illegal_ohlc_are_not_dropped(self):
        pool = self.pool([self.days[4]])
        pool.append({**pool[0], "symbol": "999999"})
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE daily_bars SET reconstructed_high=1 WHERE date=?", (str(self.days[2]),))
        rows = list(coverage_rows(self.database, pool, {"colproj": set(), "cnn": set()}, config=self.config))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row["query_charts_valid"] for row in rows))
        self.assertEqual(sum(row["raw_signal_bar_present"] for row in rows), 1)
        self.assertTrue(all(row["query_error"] for row in rows))

    def test_insufficient_window_and_known_removal_distinguished(self):
        pool = self.pool([self.days[4]])
        config = ProjectConfig(monthly_period=20, daily_window=20)
        rows = list(coverage_rows(self.database, pool, {"colproj": set(), "cnn": set()}, config=config))
        self.assertEqual(rows[0]["query_error"], "InsufficientHistoryError")
        self.assertEqual(rows[0]["entry_qualification"], "known_removal")

    def test_keys_checked_readonly_with_versions_and_no_vector_blobs(self):
        path = self.root / "index.sqlite3"
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE feature_versions(version_id TEXT,source_hash TEXT,model TEXT,status TEXT)")
            connection.execute("INSERT INTO feature_versions VALUES ('v','synthetic','colproj','ready')")
            connection.execute("CREATE TABLE samples(version_id TEXT,symbol TEXT,date TEXT,PRIMARY KEY(version_id,symbol,date))")
            connection.execute("INSERT INTO samples VALUES ('v','000001','2024-01-05')")
        (self.root / "index.json").write_text(json.dumps({"indexes": [path.name]}))
        contract = {"index_manifests": {"colproj": "index.json"}, "reconstructed_source_hash": "synthetic"}
        keys = {("000001", "2024-01-05"), ("000002", "2024-01-05")}
        self.assertEqual(requested_index_keys(self.root, contract, keys), {"colproj": {("000001", "2024-01-05")}})
        contract["reconstructed_source_hash"] = "changed"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            requested_index_keys(self.root, contract, keys)
        contract["reconstructed_source_hash"] = "synthetic"
        (self.root / "index.json").write_text(json.dumps({"indexes": [path.name, path.name]}))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            requested_index_keys(self.root, contract, keys)


if __name__ == "__main__":
    unittest.main()
