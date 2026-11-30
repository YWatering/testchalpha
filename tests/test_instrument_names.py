import json
import sqlite3
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.instrument_names import fetch_cninfo_names, sync_instrument_names  # noqa: E402
from kline_retrieval.sqlite_store import SCHEMA  # noqa: E402


class InstrumentNameTests(unittest.TestCase):
    @patch("kline_retrieval.instrument_names.subprocess.run")
    @patch("kline_retrieval.instrument_names.urlopen", side_effect=OSError("certificate verify failed"))
    def test_cninfo_fetch_falls_back_to_system_curl(self, _urlopen, run) -> None:
        run.return_value = SimpleNamespace(
            stdout=json.dumps(
                {"stockList": [{"code": "000001", "zwjc": "平安银行", "category": "A股"}]}
            ).encode("utf-8")
        )

        names = fetch_cninfo_names(timeout=3)

        self.assertEqual(names, {"000001": "平安银行"})
        command = run.call_args.args[0]
        self.assertEqual(command[0], "curl")
        self.assertNotIn("--insecure", command)
        self.assertTrue(run.call_args.kwargs["check"])

    def test_sync_updates_database_names_and_keeps_fallbacks(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "market.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.executescript(SCHEMA)
                connection.executemany(
                    "INSERT INTO instruments(symbol, name, exchange, board, status) VALUES (?, ?, ?, ?, ?)",
                    [
                        ("000333", "000333", "sz", "main", "listed"),
                        ("000002", "000002", "sz", "main", "listed"),
                    ],
                )

            report = sync_instrument_names(
                database,
                fetcher=lambda **_: {"000002": "万科A"},
            )

            with sqlite3.connect(database) as connection:
                rows = dict(connection.execute("SELECT symbol, name FROM instruments"))
            self.assertEqual(rows["000333"], "美的集团")
            self.assertEqual(rows["000002"], "万科A")
            self.assertEqual(report["updated_symbols"], 2)


if __name__ == "__main__":
    unittest.main()
