"""Shared website/batch weekly prediction preview, never a formal backtest."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
from collections import OrderedDict
from datetime import date
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Sequence

from .analytics import similarity_weights, summarize_returns
from .cnn import build_cnn_sample_embedding
from .config import ProjectConfig
from .market_data import MarketData
from .retrieval import build_sample_embedding
from .stage15_weekly import build_weekly_schedule, load_market_dates

ENGINE = "stage17-weekly-exact-preview-v1"
LABEL = "next_open_to_fifth_session_close"
MAX_BATCH_SIZE = 300
MARKET_CACHE_SIZE = 384
ELIGIBILITY_CACHE_SIZE = 2_000_000


def readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)


class LabelAvailabilityCache:
    """Eligibility is immutable within one service's pinned database snapshot."""

    def __init__(self):
        self.values = {}
        self.lock = Lock()

    def eligible(self, keys, labels):
        visible = {day.isoformat() for day in labels.schedules}
        keys = [key for key in keys if key[1] in visible]
        with self.lock:
            missing = [key for key in keys if key not in self.values]
        loaded = labels.load(missing) if missing else {}
        with self.lock:
            for key in missing:
                if len(self.values) >= ELIGIBILITY_CACHE_SIZE:
                    break
                self.values[key] = key in loaded
            return {key for key in keys if self.values.get(key, key in loaded)}


class WeeklyLabels:
    """Filter known labels before ranking, with bounded memory per index chunk."""

    def __init__(self, database: Path, schedules: dict, cutoff: date, availability_cache=None):
        self.database = database
        self.availability_cache = availability_cache
        self.schedules = {
            day: item for day, item in schedules.items()
            if item.exit_date is not None and item.exit_date <= cutoff and day < cutoff
        }

    def load(self, keys: Sequence[tuple[str, str]]) -> dict[tuple[str, str], dict]:
        if not keys or not self.schedules:
            return {}
        with readonly(self.database) as connection:
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute("CREATE TEMP TABLE requested (symbol TEXT, date TEXT, PRIMARY KEY(symbol,date))")
            connection.execute("CREATE TEMP TABLE sessions (signal TEXT PRIMARY KEY, entry TEXT, exit TEXT)")
            connection.executemany("INSERT OR IGNORE INTO requested VALUES (?,?)", keys)
            connection.executemany("INSERT INTO sessions VALUES (?,?,?)", (
                (day.isoformat(), item.entry_date.isoformat(), item.exit_date.isoformat())
                for day, item in self.schedules.items()
            ))
            rows = connection.execute("""
                SELECT k.symbol, k.date, w.entry, w.exit, e.open, x.close
                FROM requested k JOIN sessions w ON k.date=w.signal
                JOIN daily_bars s ON s.symbol=k.symbol AND s.date=k.date
                JOIN daily_bars e ON e.symbol=k.symbol AND e.date=w.entry
                JOIN daily_bars x ON x.symbol=k.symbol AND x.date=w.exit
                WHERE e.amount>0 AND x.amount>0 AND e.open>0 AND x.close>0
            """).fetchall()
        output = {}
        for symbol, day, entry, exit_day, open_price, close_price in rows:
            value = close_price / open_price - 1
            if not all(math.isfinite(number) for number in (open_price, close_price, value)):
                continue
            output[(symbol, day)] = {
                "entry_date": entry, "label_available_date": exit_day,
                "entry_raw_open": open_price, "exit_raw_close": close_price,
                "gross_return": value,
            }
        return output

    def eligible_keys(self, keys: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        if self.availability_cache is not None:
            return self.availability_cache.eligible(keys, self)
        return set(self.load(keys))


class Stage17PredictionService:
    """Explicitly enabled, pinned to the website's latest database and indexes."""

    def __init__(self, *, root: Path, config: ProjectConfig, database: Path,
                 indexes: dict, embedder=None, cache=None):
        if config.stage17_config_path is None:
            raise ValueError("阶段17研究模式未配置")
        self.root, self.config, self.database = root.resolve(), config, database.resolve()
        self.indexes, self.embedder, self.cache = indexes, embedder, cache
        research = json.loads(config.stage17_config_path.read_text(encoding="utf-8"))
        active_models = research.get("models", ["colproj"])
        if (not isinstance(active_models, list) or not active_models or
                any(model not in {"colproj", "cnn"} for model in active_models)
                or len(set(active_models)) != len(active_models) or "colproj" not in active_models):
            raise ValueError("阶段17启用模型配置不正确")
        self.indexes = {model: indexes.get(model) for model in active_models}
        contract = json.loads((self.root / research["input_contract"]).read_text(encoding="utf-8"))
        if (contract.get("format") != "stage17-input-contract-v1"
                or contract.get("old_database_fallback_allowed") is not False
                or (self.root / contract["database"]).resolve() != self.database):
            raise ValueError("阶段17网站数据库与固定输入不一致，禁止回退")
        with readonly(self.database) as connection:
            metadata = dict(connection.execute("SELECT key,value FROM dataset_meta"))
            if (metadata.get("source_hash") != contract["raw_source_hash"]
                    or metadata.get("reconstructed_source_hash") != contract["reconstructed_source_hash"]
                    or metadata.get("price_basis") != contract["price_basis"]):
                raise ValueError("阶段17网站价格版本不一致")
            self.market_dates = load_market_dates(connection)
        self.contract = contract
        for model, index in self.indexes.items():
            manifest_path = self.root / contract["index_manifests"][model]
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_paths = {(manifest_path.parent / item).resolve() for item in manifest["indexes"]}
            actual_paths = set() if index is None else {
                path.resolve() for path in getattr(index, "paths", (index.path,) if hasattr(index, "path") else ())
            }
            if (index is None or expected_paths != actual_paths or index.model != model
                    or index.source_hash != contract["reconstructed_source_hash"]
                    or not index.is_compatible(index.source_hash, config, price_basis="reconstructed")):
                raise ValueError(f"阶段17网站{model}索引与固定版本不一致")
        if "cnn" in self.indexes:
            checkpoint = config.cnn_checkpoint_path
            if (checkpoint is None or hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    != self.indexes["cnn"].checkpoint_sha256):
                raise ValueError("阶段17网站CNN检查点与索引不一致")
        self.schedules = {item.signal_date: item for item in build_weekly_schedule(
            self.market_dates, start_date=self.market_dates[0], end_date=self.market_dates[-1]
        )}
        audit = json.loads((self.root / "research/stage17/candidate_membership_audit.json").read_text(encoding="utf-8"))
        pool_path = (self.root / audit["weekly_pool_file"]).resolve()
        if (not pool_path.is_relative_to(self.root / "data/processed/stage17")
                or hashlib.sha256(pool_path.read_bytes()).hexdigest() != audit["weekly_pool_sha256"]
                or audit["raw_source_hash"] != contract["raw_source_hash"]
                or audit["reconstructed_source_hash"] != contract["reconstructed_source_hash"]
                or audit.get("historical_pool_accepted") is not False):
            raise ValueError("阶段17候选历史池版本或未验收状态不一致")
        self.members = {}
        self.member_dates = {}
        with pool_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                day = date.fromisoformat(row["signal_date"])
                key = (day, row["symbol"])
                if key in self.members or row["membership_status"] != "reverse_derived_candidate_not_accepted":
                    raise ValueError("阶段17候选成员重复或状态不正确")
                self.members[key] = row
                self.member_dates.setdefault(row['symbol'], set()).add(day)
        counts = {}
        for day, _ in self.members:
            counts[day] = counts.get(day, 0) + 1
        if not counts or any(count != 300 or day not in self.schedules for day, count in counts.items()):
            raise ValueError("阶段17候选周度成员数或信号日期不正确")
        self.pool_hash = audit["weekly_pool_sha256"]
        self._market_cache = OrderedDict()
        self._market_cache_lock = Lock()
        self._label_availability = LabelAvailabilityCache()

    def load_market(self, symbol: str) -> MarketData:
        """Bounded immutable snapshot cache; the API replaces this service on reload."""
        with self._market_cache_lock:
            market = self._market_cache.get(symbol)
            if market is None:
                market = MarketData.from_sqlite(self.database, symbols=(symbol,), price_basis='reconstructed')
                self._market_cache[symbol] = market
                if len(self._market_cache) > MARKET_CACHE_SIZE:
                    self._market_cache.popitem(last=False)
            self._market_cache.move_to_end(symbol)
            return market

    def status(self) -> dict:
        return {
            "available": True, "mode": "stage17_weekly", "status": "preview_only",
            "historical_pool_accepted": False, "formal_backtest_allowed": False,
            "source_hash": self.contract["reconstructed_source_hash"],
            "raw_source_hash": self.contract["raw_source_hash"],
            "membership_sha256": self.pool_hash, "prediction_label": LABEL,
            "retrieval_engine": ENGINE, "similarity_temperature": self.config.similarity_temperature,
            "active_models": list(self.indexes),
            "paused_models": [model for model in ("cnn",) if model not in self.indexes],
            "models": {model: {"index_version": index.version_id,
                                "checkpoint_sha256": index.checkpoint_sha256}
                       for model, index in self.indexes.items()},
            "warnings": ["候选历史成份池尚未独立验收，仅供联调预览，不是正式回测。",
                         *(["CNN检查点时间资格尚未验收；预览结果不宣称严格样本外。"]
                           if "cnn" in self.indexes else ["本轮研究仅使用ColProj，CNN对照暂缓。"]),
                         "ST筛选、公司行为及总回报口径仍有未决限制。"],
        }

    def dates(self, symbol: str, market_data: MarketData) -> list[str]:
        count = self.config.monthly_period * self.config.daily_window
        history_dates = set(market_data.dates(symbol)[count - 1:])
        return sorted(day.isoformat() for day in self.member_dates.get(symbol, ())
                      if day in history_dates)

    def predict(self, market_data: MarketData, *, symbol: str, query_date: date,
                model: str = "colproj", month_weight: float = 1, week_weight: float = 1,
                top_k: int = 20, embargo_trading_days: int = 3,
                formal: bool = False) -> dict:
        started = perf_counter()
        request = self._prepare_request(
            market_data, symbol=symbol, query_date=query_date, model=model,
            month_weight=month_weight, week_weight=week_weight, top_k=top_k,
            embargo_trading_days=embargo_trading_days, formal=formal)
        identity = request["identity"]
        matches = self.cache.get(**identity) if self.cache is not None else None
        diagnostics = {"result_cache_hit": int(matches is not None), "search_mode": ENGINE}
        if matches is None:
            query = (build_cnn_sample_embedding(market_data, symbol, query_date, self.embedder, config=self.config)
                     if model == "cnn" else build_sample_embedding(market_data, symbol, query_date, config=self.config))
            matches, search_diagnostics = request["index"].search(
                query, market_data, month_weight=month_weight, week_weight=week_weight,
                top_k=top_k, embargo_trading_days=embargo_trading_days,
                eligible_candidate_dates=set(request["labels"].schedules),
                eligible_candidate_keys=request["labels"].eligible_keys,
            )
            diagnostics.update(search_diagnostics)
            if self.cache is not None:
                self.cache.put(matches, **identity)
        return self._finish_prediction(market_data, request, matches, diagnostics, started)

    def predict_many(self, queries: Sequence[tuple[str, MarketData]], *, query_date: date,
                     model: str = "colproj", month_weight: float = 1,
                     week_weight: float = 1, top_k: int = 20,
                     embargo_trading_days: int = 3, formal: bool = False) -> list[dict]:
        """Same request checks, index arithmetic, cache and analysis as the website.

        One batch has one cutoff; no query's future label is required. The
        caller records invalid members separately rather than silently dropping
        them. Validate the entire batch before populating any cache entries.
        """
        started = perf_counter()
        if len(queries) > MAX_BATCH_SIZE:
            raise ValueError(f"批量预测最多{MAX_BATCH_SIZE}只股票")
        if len({symbol for symbol, _ in queries}) != len(queries):
            raise ValueError("批量预测包含重复股票")
        requests = [self._prepare_request(
            market, symbol=symbol, query_date=query_date, model=model,
            month_weight=month_weight, week_weight=week_weight, top_k=top_k,
            embargo_trading_days=embargo_trading_days, formal=formal)
            for symbol, market in queries]
        matches = [self.cache.get(**item["identity"]) if self.cache is not None else None
                   for item in requests]
        diagnostics = [{"result_cache_hit": int(value is not None), "search_mode": ENGINE}
                       for value in matches]
        pending, embeddings = [], []
        for number, ((symbol, market), existing) in enumerate(zip(queries, matches)):
            if existing is not None:
                continue
            query = (build_cnn_sample_embedding(market, symbol, query_date, self.embedder, config=self.config)
                     if model == "cnn" else build_sample_embedding(market, symbol, query_date, config=self.config))
            embeddings.append((query, market))
            pending.append(number)
        if pending:
            labels = requests[pending[0]]["labels"]
            found = self.indexes[model].search_many(
                embeddings, month_weight=month_weight, week_weight=week_weight,
                top_k=top_k, embargo_trading_days=embargo_trading_days,
                eligible_candidate_dates=set(labels.schedules), eligible_candidate_keys=labels.eligible_keys)
            for number, (value, info) in zip(pending, found):
                matches[number] = value
                diagnostics[number].update(info)
                if self.cache is not None:
                    self.cache.put(value, **requests[number]["identity"])
        return [self._finish_prediction(market, request, value, info, started)
                for (_, market), request, value, info in zip(queries, requests, matches, diagnostics)]

    def _prepare_request(self, market_data, *, symbol, query_date, model, month_weight,
                         week_weight, top_k, embargo_trading_days, formal):
        if formal:
            raise ValueError("历史池及当前研究输入未验收，禁止正式回测")
        if (not 1 <= top_k <= 100 or not 0 <= embargo_trading_days <= 100
                or not all(math.isfinite(value) and value >= 0 for value in (month_weight, week_weight))):
            raise ValueError("无效的检索参数")
        if market_data.source_hash != self.contract["reconstructed_source_hash"] or market_data.price_basis != "reconstructed":
            raise ValueError("查询行情不是阶段17固定的重建价格版本")
        if model not in self.indexes:
            raise ValueError(f"阶段17当前未启用{model}，请使用已启用模型")
        if model == "cnn" and self.embedder is None:
            raise ValueError("所选模型不可用")
        member = self.members.get((query_date, symbol))
        if member is None:
            raise ValueError("该日期不是候选历史池中此股票的周度信号日")
        if query_date.isoformat() not in self.dates(symbol, market_data):
            raise ValueError("当前股票历史窗口不足或信号日行情缺失")
        schedule = self.schedules[query_date]
        entry_qualification = (
            "pending_market_calendar" if schedule.entry_date is None else
            "eligible" if member["eligible_for_entry"] == "True" else "known_removal"
        )
        labels = WeeklyLabels(self.database, self.schedules, query_date, self._label_availability)
        index = self.indexes[model]
        parameters = {
            "retrieval_engine": ENGINE, "mode": "stage17_weekly", "prediction_label": LABEL,
            "raw_source_hash": self.contract["raw_source_hash"],
            "candidate_rule": "weekly_signal_known_complete_label_before_ranking",
            "membership_sha256": self.pool_hash, "month_weight": month_weight,
            "week_weight": week_weight, "day_weight": 1, "top_k": top_k,
            "embargo_trading_days": embargo_trading_days,
            "similarity_temperature": self.config.similarity_temperature,
            "checkpoint_sha256": index.checkpoint_sha256,
        }
        identity = dict(model=model, index_version=index.version_id, source_hash=index.source_hash,
                        symbol=symbol, query_date=query_date, parameters=parameters)
        return dict(member=member, schedule=schedule, labels=labels, index=index,
                    entry_qualification=entry_qualification, identity=identity,
                    parameters=parameters, symbol=symbol, query_date=query_date,
                    model=model, top_k=top_k)

    def _finish_prediction(self, market_data, request, matches, diagnostics, started):
        labels, schedule, index = (request[key] for key in ("labels", "schedule", "index"))
        member, symbol, query_date, model, top_k = (
            request[key] for key in ("member", "symbol", "query_date", "model", "top_k"))
        selected_labels = labels.load([(item.sample.symbol, item.sample.date.isoformat()) for item in matches])
        if len(selected_labels) != len(matches):
            raise ValueError("缓存候选不满足当前标签时点约束")
        weights = similarity_weights(matches, self.config.similarity_temperature)
        match_rows = []
        for match, weight in zip(matches, weights):
            label = selected_labels[(match.sample.symbol, match.sample.date.isoformat())]
            match_rows.append({
                "rank": match.rank, "symbol": match.sample.symbol, "date": match.sample.date.isoformat(),
                "distance": match.distance, "monthly_distance": match.monthly_distance,
                "weekly_distance": match.weekly_distance, "daily_distance": match.daily_distance,
                "similarity_weight": weight, "returns": {"5": label["gross_return"]}, **label,
            })
        statistics = summarize_returns(5, [row["gross_return"] for row in match_rows], weights=weights)
        diagnostics["prediction_ms"] = round((perf_counter() - started) * 1000, 3)
        return {
            "mode": "stage17_weekly", "status": "preview_ok" if len(matches) >= min(5, top_k) else "insufficient_eligible_matches",
            "price_basis": market_data.price_basis,
            "query": {"symbol": symbol, "date": query_date.isoformat()},
            "parameters": {"model": model, **request["parameters"]}, "research": {
                **self.status(), "membership": "candidate_member_not_accepted",
                "eligible_for_entry": (None if schedule.entry_date is None else
                                       member["eligible_for_entry"] == "True"),
                "entry_qualification": request["entry_qualification"],
                "entry_date": schedule.entry_date.isoformat() if schedule.entry_date else None,
                "label_exit_date": schedule.exit_date.isoformat() if schedule.exit_date else None,
                "query_future_label_required": False,
            },
            "model": {"name": model, "model_version": index.model_version,
                      "index_version": index.version_id, "checkpoint_sha256": index.checkpoint_sha256},
            "matches": match_rows, "statistics": {"5": statistics.as_dict()},
            "performance": diagnostics,
        }
