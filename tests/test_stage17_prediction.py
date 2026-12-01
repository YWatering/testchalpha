"""Synthetic fixtures for weekly research; not evidence of strategy performance."""

import csv
import hashlib
import json
import sqlite3
import sys
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient
from kline_retrieval.api import create_app
from kline_retrieval.config import ProjectConfig
from kline_retrieval.market_data import MarketData
from kline_retrieval.offline_index import OfflineFeatureIndex, CompositeOfflineFeatureIndex, build_colproj_index, _index_config, _unpack_vector, _pack_vector
from kline_retrieval.price_reconstruction import materialize_reconstructed_prices
from kline_retrieval.result_cache import RetrievalResultCache
from kline_retrieval.retrieval import SampleEmbeddings, build_sample_embedding
from kline_retrieval.sqlite_store import write_snapshot
from kline_retrieval.stage17_prediction import Stage17PredictionService, WeeklyLabels


class SyntheticEmbedder:
    def encode_query_charts(self, charts):
        from kline_retrieval.retrieval import embed_query_charts
        values = embed_query_charts(charts)
        return SampleEmbeddings(**{name: getattr(values, name) + (0.0,) * 64
                                   for name in ("monthly", "weekly", "daily")})


class Stage17PredictionTests(unittest.TestCase):
    def test_label_eligibility_cache_respects_cutoff_and_capacity(self):
        from kline_retrieval.stage17_prediction import LabelAvailabilityCache, WeeklyLabels
        from types import SimpleNamespace

        earlier, later = date(2024, 1, 5), date(2024, 1, 12)
        schedules = {earlier: SimpleNamespace(exit_date=later),
                     later: SimpleNamespace(exit_date=date(2024, 1, 19))}
        keys = [('000001', str(earlier)), ('000002', str(earlier)), ('000001', str(later))]
        cache = LabelAvailabilityCache()
        labels = WeeklyLabels(Path('not-opened'), schedules, date(2024, 1, 19), cache)
        with patch.object(labels, 'load', return_value={keys[0]: {}, keys[2]: {}}) as load:
            self.assertEqual(labels.eligible_keys(keys), {keys[0], keys[2]})
            self.assertEqual(labels.eligible_keys(keys), {keys[0], keys[2]})
            self.assertEqual(load.call_count, 1)
        early_labels = WeeklyLabels(Path('not-opened'), schedules, later, cache)
        with patch.object(early_labels, 'load', side_effect=AssertionError('must reuse visible cached keys')):
            self.assertEqual(early_labels.eligible_keys(keys), {keys[0]})
        fresh = LabelAvailabilityCache()
        labels.availability_cache = fresh
        with patch('kline_retrieval.stage17_prediction.ELIGIBILITY_CACHE_SIZE', 1), \
                patch.object(labels, 'load', return_value={keys[0]: {}, keys[2]: {}}):
            self.assertEqual(labels.eligible_keys(keys), {keys[0], keys[2]})
            self.assertEqual(len(fresh.values), 1)

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ("research/stage17", "data/processed/stage17"):
            (self.root / name).mkdir(parents=True)
        self.database = self.root / "market.sqlite3"
        days = [date(2024, 1, 1) + timedelta(days=i) for i in range(180)]
        self.days = [day for day in days if day.weekday() < 5]
        rows = []
        for symbol, base in (("000001", 10), ("000002", 20)):
            for i, day in enumerate(self.days):
                price = base + i / 10 + (i % 7) / 8
                rows.append(dict(symbol=symbol, date=str(day), open=price * .98,
                                 high=price * 1.01, low=price * .97, close=price,
                                 return_rate=0, volume=1000, amount=10000))
        write_snapshot(self.database, rows, source_hash="synthetic-raw", manifest={})
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE daily_bars SET return_rate=0, amount=10000")
        materialize_reconstructed_prices(self.database)
        self.colproj = self.root / "colproj.sqlite3"
        self.cnn = self.root / "cnn.sqlite3"
        checkpoint = self.root / "synthetic.pt"
        checkpoint.write_bytes(b"synthetic fixture, not a trained CNN")
        self.config_path = self.root / "research/stage17/research_config.json"
        self.config = ProjectConfig(
            data_path=self.database, index_path=self.colproj, cnn_index_path=self.cnn,
            cnn_checkpoint_path=checkpoint, retrieval_cache_path=self.root / "cache.sqlite3",
            stage17_config_path=self.config_path, price_basis="reconstructed",
            monthly_period=1, weekly_period=1, daily_window=2, active_symbols=("000001",),
        )
        build_colproj_index(self.database, self.colproj, config=self.config)
        with sqlite3.connect(self.colproj) as source, sqlite3.connect(self.cnn) as destination:
            source.backup(destination)
        cnn_config = {**_index_config(self.config, model="cnn", dimension=128, price_basis="reconstructed"),
                      "model_version": "synthetic-cnn", "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        with sqlite3.connect(self.cnn) as connection:
            connection.execute("UPDATE feature_versions SET model='cnn',dimension=128,config_json=?", (json.dumps(cnn_config),))
            for symbol, day, monthly, weekly, daily in connection.execute("SELECT symbol,date,monthly,weekly,daily FROM samples").fetchall():
                vectors = [_pack_vector(_unpack_vector(value) + (0.0,) * 64) for value in (monthly, weekly, daily)]
                connection.execute("UPDATE samples SET monthly=?,weekly=?,daily=? WHERE symbol=? AND date=?", (*vectors, symbol, day))
        self.indexes = {"colproj": OfflineFeatureIndex(self.colproj), "cnn": OfflineFeatureIndex(self.cnn)}
        self.market = MarketData.from_sqlite(self.database, price_basis="reconstructed")
        self.config_path.write_text(json.dumps({"input_contract": "research/stage17/input_contract.json",
                                                "models": ["colproj", "cnn"]}))
        self.contract = {
            "format": "stage17-input-contract-v1", "old_database_fallback_allowed": False,
            "database": "market.sqlite3", "raw_source_hash": "synthetic-raw",
            "reconstructed_source_hash": self.market.source_hash, "price_basis": "return_reconstructed_v1",
            "index_manifests": {"colproj": "colproj.json", "cnn": "cnn.json"},
        }
        for model in self.indexes:
            (self.root / f"{model}.json").write_text(json.dumps({"indexes": [f"{model}.sqlite3"]}))
        (self.root / "research/stage17/input_contract.json").write_text(json.dumps(self.contract))
        self.signal = self.days[-1]  # Friday; query needs no future bars.
        self.pool = self.root / "data/processed/stage17/candidate_weekly_pool.csv"
        with self.pool.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["signal_date", "symbol", "eligible_for_entry", "membership_status"])
            writer.writeheader()
            for i in range(1, 301):
                writer.writerow(dict(signal_date=str(self.signal), symbol=f"{i:06}", eligible_for_entry="True",
                                     membership_status="reverse_derived_candidate_not_accepted"))
        self.audit_path = self.root / "research/stage17/candidate_membership_audit.json"
        self.audit = {"weekly_pool_file": str(self.pool.relative_to(self.root)),
                      "weekly_pool_sha256": hashlib.sha256(self.pool.read_bytes()).hexdigest(),
                      "raw_source_hash": "synthetic-raw", "reconstructed_source_hash": self.market.source_hash,
                      "historical_pool_accepted": False}
        self.audit_path.write_text(json.dumps(self.audit))
        self.service = self.make_service()

    def make_service(self):
        return Stage17PredictionService(root=self.root, config=self.config, database=self.database,
                                        indexes=self.indexes, embedder=SyntheticEmbedder(),
                                        cache=RetrievalResultCache(self.config.retrieval_cache_path))

    def predict(self, model="colproj"):
        return self.service.predict(self.market, symbol="000001", query_date=self.signal, model=model, top_k=3)

    def test_market_cache_is_bounded_and_belongs_to_one_service(self):
        first = self.service.load_market('000001')
        self.assertIs(first, self.service.load_market('000001'))
        self.assertEqual(first.source_hash, self.market.source_hash)
        with patch('kline_retrieval.stage17_prediction.MARKET_CACHE_SIZE', 1):
            self.service.load_market('000002')
            self.assertEqual(list(self.service._market_cache), ['000002'])
            self.assertIsNot(first, self.service.load_market('000001'))
        self.assertIsNot(first, self.make_service().load_market('000001'))
        self.assertEqual(self.service.dates('000001', first), [str(self.signal)])

    def test_preview_both_models_known_weekly_labels_and_raw_open_formula(self):
        for model in ("colproj", "cnn"):
            result = self.predict(model)
            self.assertEqual(result["status"], "preview_ok")
            self.assertFalse(result["research"]["formal_backtest_allowed"])
            self.assertIsNone(result["research"]["label_exit_date"])
            self.assertEqual(result["statistics"]["5"]["count"], 3)
            for row in result["matches"]:
                self.assertEqual(date.fromisoformat(row["date"]).weekday(), 4)
                self.assertLessEqual(row["label_available_date"], str(self.signal))
                self.assertAlmostEqual(row["returns"]["5"], row["exit_raw_close"] / row["entry_raw_open"] - 1)
            self.assertAlmostEqual(result["statistics"]["5"]["weighted_mean"],
                                   sum(row["similarity_weight"] * row["gross_return"] for row in result["matches"]))

    def test_shared_scan_matches_single_queries_across_chunks_and_composite(self):
        queries = [(build_sample_embedding(self.market, symbol, self.signal, config=self.config), self.market)
                   for symbol in ("000001", "000002")]
        labels = WeeklyLabels(self.database, self.service.schedules, self.signal)
        options = dict(top_k=7, month_weight=2, week_weight=0,
                       embargo_trading_days=12, eligible_candidate_dates=set(labels.schedules),
                       eligible_candidate_keys=labels.eligible_keys)
        with patch("kline_retrieval.offline_index.INDEX_SCAN_CHUNK_SIZE", 7):
            for index in (self.indexes["colproj"], CompositeOfflineFeatureIndex([self.colproj])):
                singles = [index.search(query, market, **options) for query, market in queries]
                batches = index.search_many(queries, **options)
                self.assertEqual([row[0] for row in singles], [row[0] for row in batches])
                self.assertEqual([row[1]["index_candidate_count"] for row in singles],
                                 [row[1]["index_candidate_count"] for row in batches])
                self.assertTrue(all(row[1]["shared_scan_queries"] == 2 for row in batches))
                self.assertEqual(index.search_many([], **options), [])
                empty = index.search_many(queries, eligible_candidate_dates=set())
                self.assertEqual([row[0] for row in empty], [[], []])
        different = (build_sample_embedding(self.market, "000002", self.days[-2], config=self.config), self.market)
        with self.assertRaisesRegex(ValueError, "相同信号日期"):
            self.indexes["colproj"].search_many([queries[0], different])

    def test_batch_service_is_identical_and_reuses_website_cache(self):
        self.service.cache = None
        queries = [(symbol, self.market) for symbol in ("000001", "000002")]
        expected = [self.service.predict(market, symbol=symbol, query_date=self.signal, top_k=3)
                    for symbol, market in queries]
        self.service.cache = RetrievalResultCache(self.config.retrieval_cache_path)
        actual = self.service.predict_many(queries, query_date=self.signal, top_k=3)
        for left, right in zip(expected, actual):
            for key in ("matches", "statistics", "parameters", "research", "model"):
                self.assertEqual(left[key], right[key])
            self.assertEqual(right["performance"]["shared_scan_queries"], 2)
        with patch.object(self.indexes["colproj"], "search_many", side_effect=AssertionError("cache missed")):
            cached = self.service.predict_many(queries, query_date=self.signal, top_k=3)
            self.assertTrue(all(row["performance"]["result_cache_hit"] == 1 for row in cached))
            self.assertEqual(self.predict()["matches"], actual[0]["matches"])
        with self.assertRaisesRegex(ValueError, "重复"):
            self.service.predict_many([queries[0], queries[0]], query_date=self.signal)
        with self.assertRaisesRegex(ValueError, "禁止正式回测"):
            self.service.predict_many(queries, query_date=self.signal, formal=True)
        self.assertEqual(self.service.predict_many([], query_date=self.signal), [])

    def test_batch_api_keeps_missing_members_and_blocks_paused_model(self):
        with patch("kline_retrieval.api._load_cnn_embedder", return_value=SyntheticEmbedder()):
            app = create_app(config=self.config)
        app.state.stage17_service = self.service
        client = TestClient(app)
        query = {"symbols": ["000002", "000003", "000001", "999999"], "date": str(self.signal), "top_k": 3}
        response = client.post("/api/stage17/predict-batch", json=query)
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["rows"]
        self.assertEqual([row["symbol"] for row in rows], query["symbols"])
        self.assertEqual([row["status"] for row in rows],
                         ["preview_ok", "query_unavailable", "preview_ok", "query_unavailable"])
        for row in (rows[0], rows[2]):
            single = client.post("/api/retrieval/search", json={
                "symbol": row["symbol"], "date": str(self.signal), "mode": "stage17_weekly",
                "model": "colproj", "top_k": 3, "embargo_trading_days": 3}).json()
            self.assertEqual(single["statistics"], row["result"]["statistics"])
            self.assertEqual([{k: v for k, v in item.items() if k not in {"charts", "future_chart"}}
                              for item in single["matches"]], row["result"]["matches"])
        self.assertEqual(client.post("/api/stage17/predict-batch", json={**query, "model": "cnn"}).status_code, 422)
        self.assertEqual(client.post("/api/stage17/predict-batch", json={**query, "symbols": ["000001"] * 2}).status_code, 409)
        self.assertEqual(client.post("/api/stage17/predict-batch", json={**query, "symbols": ["000001"] * 301}).status_code, 422)

    def test_filter_happens_before_top_k_and_composite_matches(self):
        query = build_sample_embedding(self.market, "000001", self.days[80], config=self.config)
        index = self.indexes["colproj"]
        allowed = {self.days[10], self.days[20], self.days[30]}
        key_filter = lambda keys: {key for key in keys if key[0] == "000002"}
        kwargs = dict(top_k=2, eligible_candidate_dates=allowed, eligible_candidate_keys=key_filter)
        first, info = index.search(query, self.market, **kwargs)
        merged, _ = CompositeOfflineFeatureIndex([self.colproj]).search(query, self.market, **kwargs)
        self.assertEqual(info["index_candidate_count"], 3)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(row.sample.symbol == "000002" and row.sample.date in allowed for row in first))
        self.assertEqual([(row.sample.symbol, row.sample.date) for row in first],
                         [(row.sample.symbol, row.sample.date) for row in merged])
        empty, _ = index.search(query, self.market, eligible_candidate_dates=set())
        self.assertEqual(empty, [])

    def test_unavailable_and_zero_amount_labels_rejected_not_zero_filled(self):
        labeler = WeeklyLabels(self.database, self.service.schedules, self.days[25])
        unknown = [("000001", str(day)) for day in self.service.schedules if day > self.days[25]]
        self.assertEqual(labeler.load(unknown), {})
        day = next(iter(labeler.schedules))
        key = ("000001", str(day))
        self.assertIn(key, labeler.load([key]))
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE daily_bars SET amount=0 WHERE symbol=? AND date=?",
                               ("000001", str(labeler.schedules[day].entry_date)))
        self.assertEqual(labeler.load([key]), {})

    def test_cache_isolated_from_ordinary_mode_and_parameter_change(self):
        first = self.predict()
        self.assertEqual(first["performance"]["result_cache_hit"], 0)
        second = self.predict()
        self.assertEqual(second["performance"]["result_cache_hit"], 1)
        self.assertEqual(first["matches"], second["matches"])
        with sqlite3.connect(self.config.retrieval_cache_path) as connection:
            parameters = json.loads(connection.execute("SELECT parameters_json FROM retrieval_results").fetchone()[0])
        self.assertEqual(parameters["mode"], "stage17_weekly")
        self.assertEqual(parameters["raw_source_hash"], self.contract["raw_source_hash"])
        self.assertIn("prediction_label", parameters)
        changed = self.service.predict(self.market, symbol="000001", query_date=self.signal, top_k=3, month_weight=2)
        self.assertEqual(changed["performance"]["result_cache_hit"], 0)

    def test_formal_nonmember_nonweekly_and_version_mismatch_refused(self):
        with self.assertRaises(ValueError):
            self.service.predict(self.market, symbol="000001", query_date=self.signal, formal=True)
        for symbol, day in (("999999", self.signal), ("000001", self.days[-2])):
            with self.assertRaises(ValueError):
                self.service.predict(self.market, symbol=symbol, query_date=day)
        with self.assertRaises(ValueError):
            self.service.predict(self.market, symbol="000001", query_date=self.signal, month_weight=float("nan"))
        with self.assertRaises(ValueError):
            self.service.predict(MarketData.from_sqlite(self.database, price_basis="raw"), symbol="000001", query_date=self.signal)
        self.pool.write_text(self.pool.read_text() + "tampered")
        with self.assertRaisesRegex(ValueError, "候选历史池"):
            self.make_service()

    def test_api_and_direct_batch_service_prediction_parity(self):
        with patch("kline_retrieval.api._load_cnn_embedder", return_value=SyntheticEmbedder()):
            app = create_app(config=self.config)
        # Pin a genuine synthetic service; no historical evidence is promoted by this test.
        app.state.stage17_service = self.service
        client = TestClient(app)
        self.assertTrue(client.get("/api/stage17/status").json()["available"])
        dates = client.get("/api/valid-dates", params={"symbol": "000001", "mode": "stage17_weekly"}).json()
        self.assertEqual(dates["dates"], [str(self.signal)])
        self.assertEqual(dates["required_future"], 0)
        for model in ("colproj", "cnn"):
            direct = self.predict(model)
            response = client.post("/api/retrieval/search", json={
                "symbol": "000001", "date": str(self.signal), "mode": "stage17_weekly", "model": model,
                "top_k": 3, "embargo_trading_days": 3,
            })
            self.assertEqual(response.status_code, 200, response.text)
            web = response.json()
            self.assertEqual(web["statistics"], json.loads(json.dumps(direct["statistics"])))
            self.assertEqual(web["research"], direct["research"])
            for left, right in zip(direct["matches"], web["matches"]):
                self.assertEqual(left, {key: value for key, value in right.items() if key not in {"charts", "future_chart"}})
            self.assertEqual(set(web["query"]["charts"]), {"monthly", "weekly", "daily"})

    def test_input_index_and_checkpoint_mismatch_refused(self):
        wrong = dict(self.indexes, colproj=None)
        with self.assertRaisesRegex(ValueError, "索引"):
            Stage17PredictionService(root=self.root, config=self.config, database=self.database,
                                     indexes=wrong, embedder=SyntheticEmbedder())
        with self.assertRaisesRegex(ValueError, "数据库"):
            Stage17PredictionService(root=self.root, config=self.config, database=self.root / "old.sqlite3",
                                     indexes=self.indexes, embedder=SyntheticEmbedder())
        self.config.cnn_checkpoint_path.write_bytes(b"changed fixture checkpoint")
        with self.assertRaisesRegex(ValueError, "检查点"):
            self.make_service()

    def test_no_future_query_label_or_entry_qualification_filter(self):
        self.service.members[(self.signal, "000001")]["eligible_for_entry"] = "False"
        result = self.predict()
        self.assertIsNone(result["research"]["eligible_for_entry"])
        self.assertEqual(result["research"]["entry_qualification"], "pending_market_calendar")
        self.assertFalse(result["research"]["query_future_label_required"])
        self.assertEqual(len(result["matches"]), 3)
        self.assertIsNone(result["research"]["entry_date"])

    def test_known_removal_is_distinct_from_missing_execution_calendar(self):
        from kline_retrieval.stage15_weekly import build_weekly_schedule
        schedules = build_weekly_schedule(self.days, start_date=self.days[0], end_date=self.days[-1])
        earlier = next(item.signal_date for item in reversed(schedules) if item.entry_date is not None)
        self.service.members[(earlier, "000001")] = {
            "eligible_for_entry": "False", "membership_status": "reverse_derived_candidate_not_accepted",
        }
        self.service.member_dates['000001'].add(earlier)
        result = self.service.predict(self.market, symbol="000001", query_date=earlier, top_k=3)
        self.assertEqual(result["research"]["entry_qualification"], "known_removal")
        self.assertFalse(result["research"]["eligible_for_entry"])
        self.assertEqual(len(result["matches"]), 3)

    def test_cached_labels_revalidated_if_price_rows_become_unavailable(self):
        result = self.predict()
        match = result["matches"][0]
        with sqlite3.connect(self.database) as connection:
            connection.execute("UPDATE daily_bars SET amount=0 WHERE symbol=? AND date=?",
                               (match["symbol"], match["entry_date"]))
        with self.assertRaisesRegex(ValueError, "缓存候选"):
            self.predict()

    def test_colproj_only_does_not_require_cnn_index_or_checkpoint(self):
        self.config_path.write_text(json.dumps({"input_contract": "research/stage17/input_contract.json",
                                                "models": ["colproj"]}))
        (self.root / "cnn.json").unlink()
        self.config.cnn_checkpoint_path.unlink()
        service = Stage17PredictionService(
            root=self.root, config=replace(self.config, cnn_checkpoint_path=None), database=self.database,
            indexes={"colproj": self.indexes["colproj"], "cnn": None},
        )
        self.assertEqual(service.status()["active_models"], ["colproj"])
        self.assertEqual(service.status()["paused_models"], ["cnn"])
        self.assertNotIn("CNN检查点时间资格", "".join(service.status()["warnings"]))
        result = service.predict(self.market, symbol="000001", query_date=self.signal, top_k=3)
        self.assertEqual(result["status"], "preview_ok")
        with self.assertRaisesRegex(ValueError, "未启用cnn"):
            service.predict(self.market, symbol="000001", query_date=self.signal, model="cnn")

    def test_api_rejects_paused_cnn_without_affecting_ordinary_mode(self):
        self.config_path.write_text(json.dumps({"input_contract": "research/stage17/input_contract.json",
                                                "models": ["colproj"]}))
        with patch("kline_retrieval.api._load_cnn_embedder", return_value=SyntheticEmbedder()):
            app = create_app(config=self.config)
        app.state.stage17_service = self.make_service()
        client = TestClient(app)
        self.assertEqual(list(client.get("/api/stage17/status").json()["models"]), ["colproj"])
        self.assertIn("cnn", client.get("/api/retrieval/config").json()["models"])
        response = client.post("/api/retrieval/search", json={
            "symbol": "000001", "date": str(self.signal), "mode": "stage17_weekly", "model": "cnn",
        })
        self.assertEqual(response.status_code, 409)
        self.assertIn("未启用cnn", response.json()["detail"])

    def test_unknown_or_empty_active_models_rejected(self):
        for models in ([], ["other"], ["colproj", "colproj"], "colproj"):
            self.config_path.write_text(json.dumps({"input_contract": "research/stage17/input_contract.json",
                                                    "models": models}))
            with self.assertRaisesRegex(ValueError, "启用模型配置"):
                self.make_service()

    def test_unconfigured_api_cannot_silently_fall_back_to_ordinary_search(self):
        with patch("kline_retrieval.api._load_cnn_embedder", return_value=SyntheticEmbedder()):
            client = TestClient(create_app(config=replace(self.config, stage17_config_path=None)))
        self.assertFalse(client.get("/api/stage17/status").json()["available"])
        response = client.post("/api/retrieval/search", json={
            "symbol": "000001", "date": str(self.signal), "mode": "stage17_weekly", "top_k": 3,
        })
        self.assertEqual(response.status_code, 409)
        self.assertIn("未启用", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
