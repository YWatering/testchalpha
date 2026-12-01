"""Synthetic checkpoint/HTTP fixtures, not historical research evidence."""

import json
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_batch import BatchJournal, run_batches, sample_completed_predictions, validate_row


class Stage17BatchTests(unittest.TestCase):
    def test_cache_parity_samples_cover_dates_and_different_security_positions(self):
        with sqlite3.connect(':memory:') as connection:
            connection.execute('CREATE TABLE predictions(signal_date,symbol,status,payload)')
            keys = [(f'2024-01-{day:02}', f'{number:06}') for day in (5, 12, 19, 26)
                    for number in range(1, 6)]
            connection.executemany('INSERT INTO predictions VALUES (?,?,?,?)',
                                   [(day, symbol, 'preview_ok', '{}') for day, symbol in keys])
            samples = sample_completed_predictions(connection, set(keys), 3)
            self.assertEqual([row[:2] for row in samples],
                             [('2024-01-05', '000001'), ('2024-01-19', '000003'), ('2024-01-26', '000005')])
            self.assertEqual(sample_completed_predictions(connection, set(keys), 0), [])
            self.assertEqual(len(sample_completed_predictions(connection, set(keys), 10)), 4)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "preview.sqlite3"
        self.identity = {"research": {"historical_pool_accepted": False, "formal_backtest_allowed": False},
                         "parameters": {"model": "colproj"}, "index_version": "synthetic-version"}
        self.journal = BatchJournal(self.path, self.identity)
        self.pool = [("2026-01-02", "000001"), ("2026-01-02", "000002"), ("2026-01-09", "000001")]
        self.calls = []

    def response(self, day, symbols):
        return {"status": "preview_only", "date": day, "research": self.identity["research"],
                "rows": [{"symbol": symbol, "status": "query_unavailable", "error_type": "SyntheticMissing",
                          "reason": "synthetic missing data; never a zero return"} for symbol in symbols]}

    def fake_api(self, base, path, body):
        self.calls.append(body)
        return self.response(body["date"], body["symbols"])

    def run_preview(self, **kwargs):
        return run_batches(journal=self.journal, pool=self.pool, options={"model": "colproj"},
                           base_url="http://synthetic.invalid", batch_size=64,
                           request_api=self.fake_api, **kwargs)

    def test_resumption_is_idempotent_and_does_not_mix_signal_dates(self):
        first = self.run_preview(max_queries=1)
        self.assertEqual(first["recorded_stock_weeks"], 1)
        self.assertEqual(first["remaining_stock_weeks"], 2)
        self.assertEqual(first["newly_recorded_stock_weeks"], 1)
        self.journal = BatchJournal(self.path, self.identity)
        final = self.run_preview(max_queries=0)
        self.assertEqual(final["recorded_stock_weeks"], 3)
        self.assertEqual(final["status_counts"], {"query_unavailable": 3})
        self.assertEqual([row["symbols"] for row in self.calls], [["000001"], ["000002"], ["000001"]])
        repeat = self.run_preview(max_queries=0)
        self.assertEqual(repeat["already_recorded_stock_weeks"], 3)
        self.assertEqual(repeat["newly_recorded_stock_weeks"], 0)
        self.assertEqual(len(self.calls), 3)

    def test_version_or_parameter_changes_require_new_journal(self):
        with self.assertRaisesRegex(ValueError, "版本或参数"):
            BatchJournal(self.path, {**self.identity, "index_version": "new"})
        with self.assertRaisesRegex(ValueError, "版本或参数"):
            BatchJournal(self.path, {**self.identity, "parameters": {"model": "cnn"}})
        other = self.path.with_name("unrelated.sqlite3")
        with sqlite3.connect(other) as connection:
            connection.execute("CREATE TABLE original (value TEXT)")
        with self.assertRaisesRegex(ValueError, "禁止修改其他数据库"):
            BatchJournal(other, self.identity)
        with sqlite3.connect(other) as connection:
            self.assertEqual(connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [("original",)])

    def test_invalid_response_is_atomic_and_does_not_silently_drop_members(self):
        day = self.pool[0][0]
        for change in ("short", "different_symbol", "formal"):
            response = self.response(day, ["000001", "000002"])
            if change == "short":
                response["rows"].pop()
            elif change == "different_symbol":
                response["rows"][-1]["symbol"] = "999999"
            else:
                response["research"] = {**self.identity["research"], "formal_backtest_allowed": True}
            with self.assertRaises(ValueError):
                self.journal.commit(day, ["000001", "000002"], response)
            self.assertEqual(self.journal.existing(), set())

    def test_network_failure_is_not_recorded_as_missing_data(self):
        def fail(*args):
            raise TimeoutError("synthetic timeout")
        with self.assertRaises(TimeoutError):
            run_batches(journal=self.journal, pool=self.pool, options={}, base_url="http://synthetic.invalid",
                        batch_size=2, max_queries=0, request_api=fail)
        self.assertEqual(self.journal.existing(), set())

    def test_whole_member_week_is_one_atomic_batch_with_a_bounded_limit(self):
        self.pool = [('2026-01-02', f'{number:06d}') for number in range(300)]
        result = run_batches(journal=self.journal, pool=self.pool, options={},
                             base_url='http://synthetic.invalid', batch_size=300,
                             max_queries=0, request_api=self.fake_api)
        self.assertEqual(result['recorded_stock_weeks'], 300)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.calls[0]['symbols']), 300)
        for invalid in (0, 301):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run_batches(journal=self.journal, pool=self.pool, options={},
                            base_url='http://synthetic.invalid', batch_size=invalid,
                            max_queries=0, request_api=self.fake_api)

    def test_corrupted_checkpoint_is_refused(self):
        self.run_preview(max_queries=1)
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE predictions SET payload='{}'")
        with self.assertRaisesRegex(ValueError, "哈希"):
            self.journal.existing()

    def test_future_labels_and_changed_prediction_parameters_are_refused(self):
        day, symbol = self.pool[0]
        research = dict(self.identity["research"])
        result = {"status": "preview_ok", "mode": "stage17_weekly", "query": {"symbol": symbol, "date": day},
                  "price_basis": "reconstructed", "research": research, "parameters": {"model": "colproj"},
                  "model": {"name": "colproj", "index_version": "synthetic-version", "checkpoint_sha256": None},
                  "matches": [{"date": "2025-12-26", "label_available_date": day}]}
        row = {"symbol": symbol, "status": "preview_ok", "result": result}
        validate_row(row, symbol, day, self.identity)
        for changes in ({"matches": [{"date": day, "label_available_date": day}]},
                        {"matches": [{"date": "2025-12-26", "label_available_date": "2026-01-05"}]},
                        {"parameters": {"model": "cnn"}}):
            altered = json.loads(json.dumps(row))
            altered["result"].update(changes)
            with self.assertRaises(ValueError):
                validate_row(altered, symbol, day, self.identity)


if __name__ == "__main__":
    unittest.main()
