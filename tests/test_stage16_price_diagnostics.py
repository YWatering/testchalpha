import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from diagnose_stage16_prices import diagnose
from kline_retrieval.sqlite_store import SCHEMA


class Stage16PriceDiagnosticsTests(unittest.TestCase):
    def test_recurrence_pass_does_not_claim_corporate_action_explanation(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "prices.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript(SCHEMA)
                connection.executemany("INSERT INTO dataset_meta VALUES (?,?)", [
                    ("source_hash", "raw"), ("reconstructed_source_hash", "reconstructed"),
                ])
                connection.executemany(
                    "INSERT INTO daily_bars(symbol,date,open,high,low,close,return_rate,pre_close,reconstructed_close) "
                    "VALUES ('603871',?,100,100,100,100,0,?,5)",
                    [("2020-01-02", 100), ("2020-01-03", 80)],
                )
            report = diagnose(database)
        self.assertEqual(report["counts"]["rows"], 2)
        self.assertEqual(report["counts"]["return_gap_over_1bp"], 1)
        self.assertEqual(report["counts"]["gap_with_changed_pre_close"], 1)
        self.assertEqual(report["counts"]["recurrence_failures"], 0)
        self.assertEqual(report["counts"]["scale_identity_failures"], 0)
        self.assertEqual(report["counts"]["extreme_scale_rows"], 2)
        self.assertEqual(report["counts"]["extreme_rows_with_valid_recurrence"], 1)
        self.assertEqual(report["extreme_scale_symbols"][0]["symbol"], "603871")
        self.assertTrue(report["limitations"])


if __name__ == "__main__":
    unittest.main()
