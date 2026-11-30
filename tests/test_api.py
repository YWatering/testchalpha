import sys
import hashlib
import json
import shutil
import sqlite3
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from kline_retrieval.api import _ann_cache_identity, app as configured_app, create_app  # noqa: E402
from kline_retrieval.config import ProjectConfig  # noqa: E402
from kline_retrieval.sqlite_store import write_snapshot  # noqa: E402
from kline_retrieval.universe import prepare_universe_batches  # noqa: E402
from kline_retrieval.offline_index import build_colproj_index, OfflineFeatureIndex, CompositeOfflineFeatureIndex  # noqa: E402
from kline_retrieval.price_reconstruction import materialize_reconstructed_prices  # noqa: E402


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(
            create_app(
                ROOT / "data" / "demo_market_data.csv",
                config=ProjectConfig(
                    daily_window=12,
                    future_chart_window=12,
                    chart_width=64,
                    chart_height=64,
                    future_horizons=(1, 5, 10, 12, 21),
                ),
            )
        )

    def test_health_symbols_and_dates_endpoints(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.json()["dataset"]["provider"], "synthetic")

        symbols = self.client.get("/api/symbols")
        self.assertEqual(symbols.status_code, 200)
        self.assertEqual(symbols.json()["symbols"], ["ALPHA", "BETA", "DEMO"])

        dates = self.client.get("/api/dates", params={"symbol": "DEMO"})
        self.assertEqual(dates.status_code, 200)
        self.assertEqual(len(dates.json()["dates"]), 360)

    def test_health_reports_valid_dataset_manifest(self) -> None:
        with TemporaryDirectory() as directory:
            data_path = Path(directory) / "a_share.csv"
            shutil.copyfile(ROOT / "data" / "demo_market_data.csv", data_path)
            digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
            data_path.with_name("a_share.manifest.json").write_text(
                json.dumps(
                    {
                        "provider": "akshare",
                        "adjust": "qfq",
                        "data_start_date": "2023-01-01",
                        "data_end_date": "2024-01-01",
                        "sha256": digest,
                    }
                ),
                encoding="utf-8",
            )
            client = TestClient(create_app(data_path))

            dataset = client.get("/api/health").json()["dataset"]

        self.assertEqual(dataset["provider"], "akshare")
        self.assertEqual(dataset["adjust"], "qfq")

    def test_sqlite_dataset_reload_is_visible_without_restarting_app(self) -> None:
        rows = [
            {
                "symbol": "000001",
                "date": "2024-01-02",
                "open": 10.0,
                "high": 10.5,
                "low": 9.8,
                "close": 10.2,
                "volume": 1000,
            }
        ]
        with TemporaryDirectory() as directory:
            database = Path(directory) / "market.sqlite3"
            write_snapshot(database, rows, source_hash="snapshot-1", manifest={})
            client = TestClient(create_app(database))
            first = client.get("/api/health").json()

            rows[0]["close"] = 10.8
            rows[0]["high"] = 11.0
            write_snapshot(database, rows, source_hash="snapshot-2", manifest={})
            second = client.get("/api/health").json()

        self.assertEqual(first["storage"], "sqlite")
        self.assertEqual(first["source_hash"], "snapshot-1")
        self.assertEqual(second["source_hash"], "snapshot-2")

    def test_sqlite_dropdown_reads_full_universe_when_runtime_load_is_limited(self) -> None:
        rows = []
        start = date(2024, 1, 2)
        for symbol, base in (("000001", 10.0), ("000002", 20.0)):
            for offset in range(25):
                close = base + offset * 0.1
                rows.append(
                    {
                        "symbol": symbol,
                        "date": (start + timedelta(days=offset)).isoformat(),
                        "open": close,
                        "high": close + 0.2,
                        "low": close - 0.2,
                        "close": close,
                        "volume": 1000,
                    }
                )
        with TemporaryDirectory() as directory:
            database = Path(directory) / "market.sqlite3"
            write_snapshot(
                database,
                rows,
                source_hash="snapshot-universe",
                manifest={},
                instruments=[
                    {"symbol": "000001", "name": "甲", "exchange": "SSE", "board": "MAIN"},
                    {"symbol": "000002", "name": "乙", "exchange": "SZSE", "board": "MAIN"},
                ],
            )
            config = ProjectConfig(
                monthly_period=1,
                weekly_period=1,
                daily_window=1,
                future_chart_window=20,
                chart_width=64,
                chart_height=64,
                future_horizons=(1, 5, 10, 20),
                active_symbols=("000001",),
            )
            prepare_universe_batches(database, config=config, batch_size=1)
            client = TestClient(create_app(database, config=config))

            symbols = client.get("/api/symbols", params={"limit": 100}).json()
            dates = client.get("/api/dates", params={"symbol": "000002"}).json()

        self.assertEqual(symbols["total"], 2)
        self.assertEqual([item["symbol"] for item in symbols["instruments"]], ["000001", "000002"])
        self.assertEqual(len(dates["dates"]), 25)

    def test_search_endpoint_returns_charts_matches_and_statistics(self) -> None:
        dates = self.client.get("/api/dates", params={"symbol": "DEMO"}).json()["dates"]
        response = self.client.post(
            "/api/retrieval/search",
            json={
                "symbol": "DEMO",
                "date": dates[-1],
                "month_weight": 1.5,
                "week_weight": 0.5,
                "top_k": 3,
                "embargo_trading_days": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(set(payload["query"]["charts"]), {"monthly", "weekly", "daily"})
        self.assertEqual(len(payload["matches"]), 3)
        self.assertEqual(set(payload["statistics"]), {"1", "5", "10", "12", "21"})
        self.assertTrue(payload["matches"][0]["future_chart"].startswith("data:image/png;base64,"))
        self.assertGreater(payload["performance"]["candidate_count"], 3)
        self.assertIn("scoring_ms", payload["performance"])
        self.assertGreater(payload["performance"]["request_ms"], 0)

        second = self.client.post(
            "/api/retrieval/search",
            json={
                "symbol": "DEMO",
                "date": dates[-1],
                "month_weight": 1.5,
                "week_weight": 0.5,
                "top_k": 3,
                "embargo_trading_days": 3,
            },
        ).json()
        self.assertEqual(
            [(row["symbol"], row["date"], row["distance"]) for row in payload["matches"]],
            [(row["symbol"], row["date"], row["distance"]) for row in second["matches"]],
        )
        self.assertEqual(second["performance"]["cache_misses"], 0)

    def test_stage16_reports_effective_coverage_and_short_history_dates(self) -> None:
        rows = []
        start = date(2024, 1, 2)
        for symbol, count in (("000001", 30), ("000002", 5)):
            for offset in range(count):
                rows.append({
                    "symbol": symbol, "date": (start + timedelta(days=offset)).isoformat(),
                    "open": 10, "high": 11, "low": 9, "close": 10,
                    "return_rate": 0,
                })
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database, index_path = root / "market.sqlite3", root / "index.sqlite3"
            write_snapshot(
                database, rows, source_hash="raw-fixture", manifest={
                    "provider": "csmar_local_xlsx", "source_hash": "raw-fixture",
                    "data_start_date": "2024-01-02", "data_end_date": "2024-01-31",
                }, instruments=[
                    {"symbol": "000001", "name": "甲", "exchange": "SZSE", "board": "MAIN"},
                    {"symbol": "000002", "name": "乙", "exchange": "SZSE", "board": "MAIN"},
                ],
            )
            with sqlite3.connect(database) as connection:
                connection.execute("UPDATE daily_bars SET return_rate = 0")
            materialize_reconstructed_prices(database)
            config = ProjectConfig(
                data_path=database, index_path=index_path, price_basis="reconstructed",
                monthly_period=1, weekly_period=1, daily_window=2,
                active_symbols=("000001",),
            )
            prepare_universe_batches(database, config=config)
            build_colproj_index(database, index_path, config=config, symbols=("000001", "000002"))
            index = OfflineFeatureIndex(index_path)
            self.assertEqual(set(index.symbols), {"000001", "000002"})
            self.assertEqual(index.sample_symbols, ("000001",))
            self.assertEqual(CompositeOfflineFeatureIndex([index_path]).sample_symbols, ("000001",))
            client = TestClient(create_app(config=config))
            health = client.get("/api/health").json()
            self.assertEqual(health["dataset"]["provider"], "csmar_local_xlsx")
            self.assertEqual(health["dataset"]["data_end_date"], "2024-01-31")
            self.assertEqual(health["index"]["indexed_symbols"], 2)
            self.assertEqual(health["index"]["effective_indexed_symbols"], 1)
            self.assertEqual(health["models"]["colproj"]["effective_indexed_symbols"], 1)
            instruments = client.get("/api/symbols").json()["instruments"]
            self.assertTrue(instruments[0]["colproj_indexed"])
            self.assertFalse(instruments[1]["colproj_indexed"])
            self.assertFalse(instruments[1]["cnn_indexed"])
            self.assertEqual(instruments[1]["status"], "insufficient_history")
            dates = client.get("/api/valid-dates", params={"symbol": "000002"}).json()
            self.assertEqual(dates["dates"], [])
            self.assertEqual(dates["status"], "insufficient_history")
            self.assertIsNone(dates["latest_valid_date"])
            dates = client.get("/api/valid-dates", params={"symbol": "000001"}).json()
            self.assertEqual(dates["status"], "ready")
            self.assertEqual(dates["latest_trading_date"], "2024-01-31")
            self.assertEqual(dates["latest_valid_date"], "2024-01-11")

    def test_health_rejects_unrelated_sqlite_manifest(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "market.sqlite3"
            write_snapshot(database, [{
                "symbol": "000001", "date": "2024-01-02",
                "open": 10, "high": 11, "low": 9, "close": 10,
            }], source_hash="actual", manifest={
                "provider": "csmar_local_xlsx", "source_hash": "unrelated",
            })
            health = TestClient(create_app(database)).get("/api/health").json()
            self.assertEqual(health["dataset"]["provider"], "local_file")

    def test_search_endpoint_rejects_non_fixed_day_weight(self) -> None:
        response = self.client.post(
            "/api/retrieval/search",
            json={
                "symbol": "DEMO",
                "date": "2024-01-03",
                "day_weight": 2,
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_static_homepage_is_available(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Pattern Atlas", response.text)

    def test_missing_configured_dataset_returns_service_unavailable(self) -> None:
        with TemporaryDirectory() as directory:
            missing_data_path = Path(directory) / "not-downloaded.csv"
            with patch.dict("os.environ", {"KLINE_DATA_PATH": str(missing_data_path)}):
                response = TestClient(configured_app).get("/api/health")

        self.assertEqual(response.status_code, 503)
        self.assertIn("无法加载配置的行情数据", response.json()["detail"])

    def test_ann_cache_identity_supports_cnn_and_rejects_wrong_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "cnn-ann.json"
            manifest.write_text(
                json.dumps(
                    {
                        "format": "kline-ann-manifest-v1",
                        "model": "cnn",
                        "version_id": "ann-cnn-v1",
                        "source_hash": "source-v1",
                        "checkpoint_sha256": "checkpoint-v1",
                    }
                ),
                encoding="utf-8",
            )

            valid = _ann_cache_identity(
                manifest,
                "source-v1",
                expected_model="cnn",
                expected_checkpoint="checkpoint-v1",
            )
            invalid = _ann_cache_identity(
                manifest,
                "source-v1",
                expected_model="cnn",
                expected_checkpoint="checkpoint-v2",
            )

        self.assertEqual(valid, ("ann-cnn-v1", "source-v1"))
        self.assertIsNone(invalid)


if __name__ == "__main__":
    unittest.main()
