import json
import os
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import test_stage16_index_verification as index_fixtures
from stage16_release import (
    REVIEW_KEYS, activate, atomic_json, check, digest, prepare, read_json,
    restore, serving_environment,
)


class Stage16ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.fixture = index_fixtures.Stage16IndexVerificationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.checkpoint = self.root / "cnn.pt"
        self.checkpoint.write_bytes(b"fixture-checkpoint")
        with sqlite3.connect(self.fixture.shards["cnn"]) as connection:
            version, config = connection.execute("SELECT version_id,config_json FROM feature_versions").fetchone()
            config = json.loads(config)
            config["checkpoint_sha256"] = digest(self.checkpoint)
            connection.execute("UPDATE feature_versions SET config_json=? WHERE version_id=?", (json.dumps(config), version))
        self.api = self.root / "api.json"
        atomic_json(self.api, {"status": "passed", "source_hash": "fixture", "universe_symbols": 2, "effective_symbols": 1})
        self.review = self.root / "review.json"
        atomic_json(self.review, {"source_hash": "fixture", "checks": {
            key: {"status": "confirmed", "evidence": "synthetic test fixture, not source confirmation"}
            for key in REVIEW_KEYS
        }})
        self.profile = self.root / "release.json"
        self.active = self.root / "active.json"

    def prepare(self, output=None):
        return prepare(self.fixture.database, self.fixture.manifests["colproj"], self.fixture.manifests["cnn"],
                       self.checkpoint, self.api, self.review, output or self.profile)

    def test_full_prepare_activate_and_restore_without_modifying_inputs(self):
        profile = self.prepare()
        self.assertEqual(check(self.profile)["status"], "ready")
        activate(self.profile, self.active)
        first_pointer = read_json(self.active)
        second = self.root / "release-v2.json"
        self.prepare(second)
        activate(second, self.active)
        self.assertEqual(read_json(self.active)["profile"], str(second.resolve()))
        restore(self.active)
        self.assertEqual(read_json(self.active), first_pointer)
        self.assertEqual({path: digest(Path(path)) for path in profile["fingerprints"]}, profile["fingerprints"])

    def test_unconfirmed_semantics_block_activation(self):
        review = read_json(self.review)
        review["checks"]["st_filter"]["status"] = "pending"
        atomic_json(self.review, review)
        profile = self.prepare()
        self.assertEqual(profile["blockers_at_preparation"], ["st_filter"])
        with self.assertRaisesRegex(ValueError, "st_filter"):
            activate(self.profile, self.active)
        self.assertFalse(self.active.exists())

    def test_changed_source_review_requires_new_profile(self):
        self.prepare()
        review = read_json(self.review)
        review["checks"]["st_filter"]["evidence"] = "changed"
        atomic_json(self.review, review)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            check(self.profile)

    def test_rejects_deleted_shards_and_preserves_active_pointer(self):
        self.prepare()
        activate(self.profile, self.active)
        before = self.active.read_bytes()
        self.fixture.shards["cnn"].unlink()
        with self.assertRaises(OSError):
            activate(self.profile, self.active)
        self.assertEqual(self.active.read_bytes(), before)

    def test_rejects_checkpoint_mismatch(self):
        self.checkpoint.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            self.prepare()
        self.assertFalse(self.profile.exists())

    def test_rejects_api_evidence_from_wrong_source(self):
        atomic_json(self.api, {"status": "passed", "source_hash": "wrong"})
        with self.assertRaisesRegex(ValueError, "API evidence"):
            self.prepare()

    def test_rejects_uncheckpointed_wal(self):
        Path(str(self.fixture.database) + "-wal").write_bytes(b"pending")
        with self.assertRaisesRegex(ValueError, "Uncheckpointed"):
            self.prepare()

    def test_atomic_write_failure_preserves_previous_bytes(self):
        atomic_json(self.active, {"before": True})
        before = self.active.read_bytes()
        files = set(self.root.iterdir())
        with patch("stage16_release.os.replace", side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                atomic_json(self.active, {"after": True})
        self.assertEqual(self.active.read_bytes(), before)
        self.assertEqual(set(self.root.iterdir()), files)

    def test_rejects_restore_when_previous_inputs_are_missing(self):
        self.prepare()
        activate(self.profile, self.active)
        second = self.root / "release-v2.json"
        self.prepare(second)
        activate(second, self.active)
        before = self.active.read_bytes()
        self.profile.unlink()
        with self.assertRaises(OSError):
            restore(self.active)
        self.assertEqual(self.active.read_bytes(), before)

    def test_isolates_serving_environment_from_stale_shell_settings(self):
        self.prepare()
        with patch.dict(os.environ, {"KLINE_ANN_INDEX_PATH": "old-ann", "KLINE_CHART_WIDTH": "36"}):
            environment = serving_environment(self.profile)
        self.assertEqual(environment["KLINE_ANN_INDEX_PATH"], "")
        self.assertEqual(environment["KLINE_CHART_WIDTH"], "64")
        self.assertEqual(environment["KLINE_PRICE_BASIS"], "reconstructed")

    def test_refuses_profile_overwrite(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_review_without_evidence_or_with_wrong_snapshot_is_blocked(self):
        review = read_json(self.review)
        review["source_hash"] = "different"
        review["checks"]["return_rate"]["evidence"] = ""
        atomic_json(self.review, review)
        profile = self.prepare()
        self.assertEqual(profile["blockers_at_preparation"], ["review_source_hash_mismatch", "return_rate"])

    def test_changed_shard_bytes_are_rejected(self):
        self.prepare()
        with sqlite3.connect(self.fixture.shards["cnn"]) as connection:
            connection.execute("UPDATE return_labels SET return_5=0.99")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            activate(self.profile, self.active)
        self.assertFalse(self.active.exists())

    def test_changed_profile_after_activation_is_rejected(self):
        self.prepare()
        activate(self.profile, self.active)
        profile = read_json(self.profile)
        profile["environment"]["KLINE_CHART_WIDTH"] = "36"
        atomic_json(self.profile, profile)
        from stage16_release import checked_pointer
        with self.assertRaisesRegex(ValueError, "changed after activation"):
            checked_pointer(read_json(self.active))

    def test_refuses_manually_changed_chart_contract_before_activation(self):
        self.prepare()
        profile = read_json(self.profile)
        profile["environment"]["KLINE_CHART_WIDTH"] = "36"
        atomic_json(self.profile, profile)
        with self.assertRaisesRegex(ValueError, "chart/price contract"):
            activate(self.profile, self.active)
        self.assertFalse(self.active.exists())


if __name__ == "__main__":
    unittest.main()
