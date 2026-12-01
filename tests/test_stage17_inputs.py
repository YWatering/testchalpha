import copy
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_inputs import main, verify_inputs


class Stage17InputsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.contract = {
            "format": "stage17-input-contract-v1",
            "database": "new.sqlite3",
            "raw_source_hash": "new-raw",
            "reconstructed_source_hash": "new-reconstructed",
            "price_basis": "return_reconstructed_v1",
            "expected_rows": 1,
            "expected_symbols": 1,
            "data_start_date": "2026-11-27",
            "data_end_date": "2026-11-27",
            "index_manifests": {"colproj": "colproj.json", "cnn": "cnn.json"},
            "expected_batches_per_model": 1,
            "expected_samples_per_model": 1,
            "old_database_fallback_allowed": False,
            "limitations": ["Source semantics pending."],
        }
        with sqlite3.connect(self.root / "new.sqlite3") as connection:
            connection.execute("CREATE TABLE dataset_meta (key TEXT, value TEXT)")
            connection.executemany("INSERT INTO dataset_meta VALUES (?, ?)", [
                ("source_hash", "new-raw"),
                ("reconstructed_source_hash", "new-reconstructed"),
                ("price_basis", "return_reconstructed_v1"),
            ])
            connection.execute("CREATE TABLE daily_bars (symbol TEXT, date TEXT)")
            connection.execute("INSERT INTO daily_bars VALUES ('000001', '2026-11-27')")
        for model in ("cnn", "colproj"):
            with sqlite3.connect(self.root / f"{model}.sqlite3") as connection:
                connection.execute("CREATE TABLE feature_versions "
                                   "(source_hash TEXT, model TEXT, status TEXT, sample_count INTEGER)")
                connection.execute("INSERT INTO feature_versions VALUES (?, ?, 'ready', 1)",
                                   ("new-reconstructed", model))
            (self.root / f"{model}.json").write_text(json.dumps({
                "format": ("kline-cnn-index-manifest-v1" if model == "cnn"
                           else "kline-index-manifest-v1"),
                "source_hash": "new-reconstructed", "indexes": [f"{model}.sqlite3"]
            }), encoding="utf-8")
        (self.root / "contract.json").write_text(json.dumps(self.contract), encoding="utf-8")

    def test_matching_latest_inputs_pass_without_writes(self):
        paths = list(self.root.iterdir())
        before = {path: path.read_bytes() for path in paths}
        result = verify_inputs(self.contract, self.root)
        self.assertEqual(result["status"], "input_metadata_verified")
        self.assertFalse(result["backtest_performed"])
        self.assertFalse(result["formal_website_modified"])
        self.assertEqual(result["indexes"]["cnn"]["samples"], 1)
        self.assertEqual(before, {path: path.read_bytes() for path in paths})

    def test_old_database_hash_is_rejected(self):
        contract = copy.deepcopy(self.contract)
        contract["raw_source_hash"] = "old-raw"
        with self.assertRaisesRegex(ValueError, "source_hash mismatch"):
            verify_inputs(contract, self.root)

    def test_cross_version_index_is_rejected(self):
        with sqlite3.connect(self.root / "cnn.sqlite3") as connection:
            connection.execute("UPDATE feature_versions SET source_hash='old-reconstructed'")
        with self.assertRaisesRegex(ValueError, "shard source/model/status mismatch"):
            verify_inputs(self.contract, self.root)

    def test_missing_database_is_not_created_and_no_fallback(self):
        contract = copy.deepcopy(self.contract)
        contract["database"] = "missing.sqlite3"
        with self.assertRaises(sqlite3.OperationalError):
            verify_inputs(contract, self.root)
        self.assertFalse((self.root / "missing.sqlite3").exists())

    def test_fallback_flag_is_rejected(self):
        contract = copy.deepcopy(self.contract)
        contract["old_database_fallback_allowed"] = True
        with self.assertRaisesRegex(ValueError, "fallback"):
            verify_inputs(contract, self.root)

    def test_actual_coverage_is_checked(self):
        contract = copy.deepcopy(self.contract)
        contract["expected_rows"] = 2
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            verify_inputs(contract, self.root)

    def test_duplicate_shards_rejected(self):
        (self.root / "cnn.json").write_text(json.dumps({
            "format": "kline-cnn-index-manifest-v1", "source_hash": "new-reconstructed",
            "indexes": ["cnn.sqlite3", "cnn.sqlite3"]
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate path"):
            verify_inputs(self.contract, self.root)

    def test_output_cannot_overwrite_any_input(self):
        for filename in ("new.sqlite3", "contract.json", "cnn.json", "cnn.sqlite3"):
            with self.subTest(filename=filename):
                path = self.root / filename
                before = path.read_bytes()
                self.assertEqual(main(["--root", str(self.root), "--contract", "contract.json",
                                       "--output", filename]), 1)
                self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
