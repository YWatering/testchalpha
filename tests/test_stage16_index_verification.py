import json
import sqlite3
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from verify_stage16_indexes import verify_indexes  # noqa: E402
from kline_retrieval.config import ProjectConfig  # noqa: E402
from kline_retrieval.offline_index import INDEX_SCHEMA, _index_config  # noqa: E402


class Stage16IndexVerificationTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.database = self.root / "candidate.sqlite3"
        self.manifests = {}
        self.shards = {}
        symbols = ["000001", "000002"]
        with sqlite3.connect(self.database) as connection:
            connection.executescript(
                "CREATE TABLE dataset_meta (key TEXT, value TEXT);"
                "CREATE TABLE universe_symbols (symbol TEXT, valid_sample_count INTEGER);"
                "CREATE TABLE universe_batches (batch_id TEXT, symbols_json TEXT);"
            )
            connection.executemany("INSERT INTO dataset_meta VALUES (?,?)", [
                ("price_basis", "return_reconstructed_v1"), ("reconstructed_source_hash", "fixture"),
            ])
            connection.executemany("INSERT INTO universe_symbols VALUES (?,?)", [("000001", 2), ("000002", 0)])
            connection.execute("INSERT INTO universe_batches VALUES (?,?)", ("a-share-0001", json.dumps(symbols)))
        for model, dimension in (("colproj", 64), ("cnn", 128)):
            shard = self.root / model / "a-share-0001.sqlite3"
            shard.parent.mkdir()
            self.shards[model] = shard
            config = _index_config(ProjectConfig(price_basis="reconstructed"), model=model, dimension=dimension)
            if model == "cnn":
                config["checkpoint_sha256"] = "fixture-checkpoint"
            vector = struct.pack(f"<{dimension}f", *([1.0] * dimension))
            with sqlite3.connect(shard) as connection:
                connection.executescript(INDEX_SCHEMA)
                connection.execute("INSERT INTO feature_versions VALUES (?,?,?,?,?,?,?,?,?,?)", (
                    "version", "fixture", json.dumps(config), json.dumps(symbols), model,
                    dimension, "ready", 2, "now", "now",
                ))
                for day in ("2020-01-02", "2020-01-03"):
                    connection.execute("INSERT INTO samples VALUES (?,?,?,?,?,?)", ("version", "000001", day, vector, vector, vector))
                    connection.execute("INSERT INTO return_labels VALUES (?,?,?,?,?,?,?,?)", ("version", "000001", day, 10.0, 0.01, 0.02, 0.03, 0.04))
            manifest = self.root / f"{model}.json"
            manifest.write_text(json.dumps({"indexes": [str(shard.relative_to(self.root))]}), encoding="utf-8")
            self.manifests[model] = manifest

    def verify(self):
        return verify_indexes(self.database, self.manifests["colproj"], self.manifests["cnn"])

    def test_complete_report_distinguishes_short_history_symbols(self):
        report = self.verify()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["configured_symbols"], 2)
        self.assertEqual(report["effective_symbols"], 1)
        self.assertEqual(report["sample_count_per_model"], 2)
        self.assertTrue(report["batches"][0]["paired_labels_identical"])

    def test_incomplete_manifests_are_not_marked_complete(self):
        self.manifests["cnn"].write_text(json.dumps({"indexes": []}), encoding="utf-8")
        report = self.verify()
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["remaining_batches"], ["a-share-0001"])

    def test_rejects_changed_return_label(self):
        with sqlite3.connect(self.shards["cnn"]) as connection:
            connection.execute("UPDATE return_labels SET return_5=0.5")
        with self.assertRaisesRegex(ValueError, "Paired return labels differ"):
            self.verify()

    def test_rejects_missing_label_key(self):
        with sqlite3.connect(self.shards["cnn"]) as connection:
            connection.execute("UPDATE return_labels SET date='2020-02-01' WHERE date='2020-01-02'")
        with self.assertRaisesRegex(ValueError, "Vector/label coverage mismatch"):
            self.verify()

    def test_rejects_wrong_vector_length(self):
        with sqlite3.connect(self.shards["cnn"]) as connection:
            connection.execute("UPDATE samples SET daily=x'00'")
        with self.assertRaisesRegex(ValueError, "Vector/label coverage mismatch"):
            self.verify()

    def test_rejects_wrong_snapshot_hash(self):
        with sqlite3.connect(self.shards["cnn"]) as connection:
            connection.execute("UPDATE feature_versions SET source_hash='wrong'")
        with self.assertRaisesRegex(ValueError, "Version/configuration mismatch"):
            self.verify()

    def test_rejects_wrong_per_symbol_coverage(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE universe_symbols SET valid_sample_count=3 WHERE symbol='000001'")
        with self.assertRaisesRegex(ValueError, "Sample coverage mismatch"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
