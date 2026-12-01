"""Persistent ColProj feature storage and exact multi-scale retrieval."""

from __future__ import annotations

import json
import sqlite3
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, Sequence

from .analytics import calculate_forward_returns
from .config import DEFAULT_CONFIG, ProjectConfig
from .market_data import MarketData
from .retrieval import (
    RetrievalSample,
    SampleEmbeddings,
    SimilarityMatch,
    build_sample_embedding,
    weighted_distance,
)


INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS feature_versions (
    version_id TEXT PRIMARY KEY,
    source_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    model TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    status TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    version_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    monthly BLOB NOT NULL,
    weekly BLOB NOT NULL,
    daily BLOB NOT NULL,
    PRIMARY KEY (version_id, symbol, date),
    FOREIGN KEY (version_id) REFERENCES feature_versions(version_id)
);
CREATE INDEX IF NOT EXISTS idx_samples_version_date
    ON samples (version_id, date);
CREATE INDEX IF NOT EXISTS idx_samples_version_symbol_date
    ON samples (version_id, symbol, date);
CREATE TABLE IF NOT EXISTS return_labels (
    version_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    base_close REAL NOT NULL,
    return_1 REAL NOT NULL,
    return_5 REAL NOT NULL,
    return_10 REAL NOT NULL,
    return_20 REAL NOT NULL,
    PRIMARY KEY (version_id, symbol, date),
    FOREIGN KEY (version_id) REFERENCES feature_versions(version_id)
);
"""

INDEX_SCAN_CHUNK_SIZE = 65536


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    index_path: Path
    version_id: str
    symbol_count: int
    sample_count: int
    inserted_count: int
    skipped_count: int
    elapsed_seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "index_path": str(self.index_path),
            "version_id": self.version_id,
            "symbol_count": self.symbol_count,
            "sample_count": self.sample_count,
            "inserted_count": self.inserted_count,
            "skipped_count": self.skipped_count,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def build_colproj_index(
    database_path: str | Path,
    index_path: str | Path,
    *,
    symbols: Sequence[str] | None = None,
    config: ProjectConfig = DEFAULT_CONFIG,
    replace: bool = False,
    batch_size: int = 500,
) -> IndexBuildResult:
    """Build or incrementally extend a versioned exact ColProj index."""

    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    if tuple(config.future_horizons) != (1, 5, 10, 20):
        raise ValueError("阶段九索引要求 future_horizons 固定为 (1, 5, 10, 20)")
    started = perf_counter()
    source_data = MarketData.from_sqlite(
        database_path,
        symbols=symbols,
        price_basis=config.price_basis,
    )
    selected_symbols = tuple(symbols) if symbols else source_data.symbols
    if tuple(selected_symbols) != source_data.symbols:
        selected_symbols = tuple(symbol for symbol in selected_symbols if symbol in source_data.symbols)
    if not selected_symbols:
        raise ValueError("没有可用于构建索引的股票")

    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    effective_config = _index_config(config, price_basis=source_data.price_basis)
    version_id = _version_id(
        config,
        selected_symbols,
        source_hash=source_data.source_hash,
        price_basis=source_data.price_basis,
    )
    config_json = json.dumps(effective_config, ensure_ascii=False, sort_keys=True)
    symbols_json = json.dumps(list(selected_symbols), ensure_ascii=False)
    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(path, timeout=60) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.executescript(INDEX_SCHEMA)
        existing = connection.execute(
            "SELECT status, config_json FROM feature_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if existing and json.loads(existing[1]) != json.loads(config_json):
            raise ValueError("索引版本配置与当前配置不一致，请更换 index_path 或使用 --replace")
        if replace:
            connection.execute("DELETE FROM return_labels WHERE version_id = ?", (version_id,))
            connection.execute("DELETE FROM samples WHERE version_id = ?", (version_id,))
        connection.execute(
            """
            INSERT INTO feature_versions
                (version_id, source_hash, config_json, symbols_json, model, dimension,
                 status, sample_count, created_at_utc, updated_at_utc)
            VALUES (?, ?, ?, ?, 'colproj', ?, 'building', 0, ?, ?)
            ON CONFLICT(version_id) DO UPDATE SET
                source_hash=excluded.source_hash,
                symbols_json=excluded.symbols_json,
                status='building',
                updated_at_utc=excluded.updated_at_utc
            """,
            (version_id, source_data.source_hash or "", config_json, symbols_json,
             config.chart_width, now, now),
        )
        existing_keys = set()
        if not replace:
            existing_keys = {
                (row[0], row[1])
                for row in connection.execute(
                    "SELECT symbol, date FROM samples WHERE version_id = ?", (version_id,)
                )
            }

        sample_rows: list[tuple[object, ...]] = []
        label_rows: list[tuple[object, ...]] = []
        inserted_count = 0
        skipped_count = 0
        for symbol in selected_symbols:
            dates = source_data.dates(symbol)
            first_valid = config.monthly_period * config.daily_window - 1
            last_valid = len(dates) - max(config.future_horizons) - 1
            if last_valid < first_valid:
                continue
            for index in range(first_valid, last_valid + 1):
                trading_date = dates[index]
                key = (symbol, trading_date.isoformat())
                if key in existing_keys:
                    skipped_count += 1
                    continue
                sample = build_sample_embedding(
                    source_data, symbol, trading_date, config=config
                )
                returns = calculate_forward_returns(
                    source_data, symbol, trading_date, config.future_horizons
                )
                values = dict(returns.values)
                sample_rows.append(
                    (
                        version_id,
                        symbol,
                        trading_date.isoformat(),
                        _pack_vector(sample.embeddings.monthly),
                        _pack_vector(sample.embeddings.weekly),
                        _pack_vector(sample.embeddings.daily),
                    )
                )
                label_rows.append(
                    (
                        version_id,
                        symbol,
                        trading_date.isoformat(),
                        returns.base_close,
                        values[1],
                        values[5],
                        values[10],
                        values[20],
                    )
                )
                if len(sample_rows) >= batch_size:
                    inserted_count += _insert_batches(connection, sample_rows, label_rows)
                    sample_rows.clear()
                    label_rows.clear()
        if sample_rows:
            inserted_count += _insert_batches(connection, sample_rows, label_rows)

        sample_count = connection.execute(
            "SELECT COUNT(*) FROM samples WHERE version_id = ?", (version_id,)
        ).fetchone()[0]
        connection.execute(
            """
            UPDATE feature_versions
            SET source_hash = ?, status = 'ready', sample_count = ?, updated_at_utc = ?
            WHERE version_id = ?
            """,
            (source_data.source_hash or "", sample_count, datetime.now(timezone.utc).isoformat(), version_id),
        )
        connection.commit()

    return IndexBuildResult(
        index_path=path,
        version_id=version_id,
        symbol_count=len(selected_symbols),
        sample_count=sample_count,
        inserted_count=inserted_count,
        skipped_count=skipped_count,
        elapsed_seconds=perf_counter() - started,
    )


class OfflineFeatureIndex:
    """Read a ready index and return the same ``SimilarityMatch`` contract as scanning."""

    def __init__(self, index_path: str | Path, version_id: str | None = None) -> None:
        self.path = Path(index_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"离线特征索引不存在: {self.path}")
        with sqlite3.connect(self.path) as connection:
            connection.executescript(INDEX_SCHEMA)
            rows = connection.execute(
                """
                SELECT version_id, source_hash, config_json, symbols_json, model,
                       dimension, status, sample_count
                FROM feature_versions
                WHERE status = 'ready'
                ORDER BY updated_at_utc DESC
                """
            ).fetchall()
        if not rows:
            raise ValueError(f"离线特征索引没有 ready 版本: {self.path}")
        selected = next((row for row in rows if row[0] == version_id), rows[0])
        self.version_id = selected[0]
        self.source_hash = selected[1]
        self.config = json.loads(selected[2])
        self.symbols = tuple(json.loads(selected[3]))
        self.model = selected[4]
        self.dimension = int(selected[5])
        self.sample_count = int(selected[7])
        self.model_version = str(self.config.get("model_version", self.model))
        self.checkpoint_sha256 = self.config.get("checkpoint_sha256")

    @cached_property
    def sample_symbols(self) -> tuple[str, ...]:
        """Exclude configured symbols that have no usable samples in this version."""
        with sqlite3.connect(self.path) as connection:
            return tuple(
                symbol for symbol in self.symbols
                if connection.execute(
                    "SELECT 1 FROM samples WHERE version_id = ? AND symbol = ? LIMIT 1",
                    (self.version_id, symbol),
                ).fetchone() is not None
            )

    def is_compatible(
        self,
        source_hash: str | None,
        config: ProjectConfig,
        *,
        price_basis: str | None = None,
    ) -> bool:
        expected = _index_config(config, model=self.model, dimension=self.dimension)
        if config.price_basis == "active":
            expected["price_basis"] = price_basis or "raw"
            stored_basis = self.config.get("price_basis", "raw")
            if stored_basis != expected["price_basis"]:
                return False
        return self.source_hash == (source_hash or "") and all(
            self.config.get(key) == value for key, value in expected.items()
        )

    def search(
        self,
        query: RetrievalSample,
        market_data: MarketData,
        *,
        month_weight: float = 1.0,
        week_weight: float = 1.0,
        day_weight: float = 1.0,
        top_k: int = 20,
        embargo_trading_days: int = 0,
        eligible_candidate_dates: set[date] | None = None,
        eligible_candidate_keys: Callable[[Sequence[tuple[str, str]]], set[tuple[str, str]]] | None = None,
    ) -> tuple[list[SimilarityMatch], dict[str, int | float]]:
        started = perf_counter()
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        query_dates = market_data.dates(query.symbol)
        query_positions = {trading_date: index for index, trading_date in enumerate(query_dates)}
        query_index = query_positions.get(query.date)
        if query_index is None:
            raise ValueError(f"查询日期不在行情数据中: {query.symbol} {query.date}")
        ranked_rows: list[tuple[float, tuple[str, str, bytes, bytes, bytes]]] = []
        candidate_count = 0
        with sqlite3.connect(self.path) as connection:
            date_join = ""
            if eligible_candidate_dates is not None:
                connection.execute("PRAGMA temp_store=MEMORY")
                connection.execute("CREATE TEMP TABLE eligible_dates (date TEXT PRIMARY KEY)")
                connection.executemany("INSERT INTO eligible_dates VALUES (?)", (
                    (item.isoformat(),) for item in sorted(eligible_candidate_dates)
                ))
                date_join = "JOIN eligible_dates e ON e.date = s.date"
            cursor = connection.execute(
                f"""
                SELECT s.symbol, s.date, s.monthly, s.weekly, s.daily
                FROM samples s {date_join}
                WHERE s.version_id = ? AND s.date < ?
                """,
                (self.version_id, query.date.isoformat()),
            )
            while True:
                rows = cursor.fetchmany(INDEX_SCAN_CHUNK_SIZE)
                if not rows:
                    break
                eligible_keys = (eligible_candidate_keys([(row[0], row[1]) for row in rows])
                                 if eligible_candidate_keys is not None else None)
                candidate_rows: list[tuple[str, str, bytes, bytes, bytes]] = []
                for row in rows:
                    symbol, date_text = row[0], row[1]
                    if eligible_keys is not None and (symbol, date_text) not in eligible_keys:
                        continue
                    if symbol == query.symbol:
                        candidate_index = query_positions.get(date.fromisoformat(date_text))
                        if candidate_index is None:
                            continue
                        distance_in_trading_days = query_index - candidate_index
                        if distance_in_trading_days <= embargo_trading_days:
                            continue
                    candidate_rows.append((symbol, date_text, row[2], row[3], row[4]))
                if not candidate_rows:
                    continue

                distances = _distance_rows(
                    query.embeddings,
                    candidate_rows,
                    month_weight=month_weight,
                    week_weight=week_weight,
                    day_weight=day_weight,
                )
                candidate_count += len(candidate_rows)
                batch_top = _top_k_rows(distances, candidate_rows, top_k)
                ranked_rows.extend(batch_top)
                ranked_rows.sort(key=lambda item: (item[0], item[1][0], item[1][1]))
                del ranked_rows[top_k:]

        if not ranked_rows:
            return [], {"index_candidate_count": 0, "index_ms": round((perf_counter() - started) * 1000, 3)}

        matches = _ranked_matches(query.embeddings, ranked_rows, month_weight, week_weight, day_weight)
        return matches, {
            "index_candidate_count": candidate_count,
            "index_ms": round((perf_counter() - started) * 1000, 3),
        }

    def search_many(
        self,
        queries: Sequence[tuple[RetrievalSample, MarketData]],
        *,
        month_weight: float = 1.0,
        week_weight: float = 1.0,
        day_weight: float = 1.0,
        top_k: int = 20,
        embargo_trading_days: int = 0,
        eligible_candidate_dates: set[date] | None = None,
        eligible_candidate_keys: Callable[[Sequence[tuple[str, str]]], set[tuple[str, str]]] | None = None,
    ) -> list[tuple[list[SimilarityMatch], dict[str, int | float]]]:
        """Share one bounded scan for queries with the same information cutoff.

        Keep per-query matrix-vector arithmetic identical to ``search``. Only
        database reads, label eligibility and decoding of vectors are shared.
        """
        if not queries:
            return []
        if len({query.date for query, _ in queries}) != 1:
            raise ValueError("批量检索必须使用相同信号日期")
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        options = dict(month_weight=month_weight, week_weight=week_weight,
                       day_weight=day_weight, top_k=top_k,
                       embargo_trading_days=embargo_trading_days,
                       eligible_candidate_dates=eligible_candidate_dates,
                       eligible_candidate_keys=eligible_candidate_keys)
        try:
            import numpy as np
        except ImportError:
            return [self.search(query, market, **options) for query, market in queries]
        started = perf_counter()
        positions = []
        for query, market in queries:
            lookup = {day.isoformat(): i for i, day in enumerate(market.dates(query.symbol))}
            if query.date.isoformat() not in lookup:
                raise ValueError(f"查询日期不在行情数据中: {query.symbol} {query.date}")
            positions.append(lookup)
        ranked = [[] for _ in queries]
        counts = [0 for _ in queries]
        with sqlite3.connect(self.path) as connection:
            date_join = ""
            if eligible_candidate_dates is not None:
                connection.execute("PRAGMA temp_store=MEMORY")
                connection.execute("CREATE TEMP TABLE eligible_dates (date TEXT PRIMARY KEY)")
                connection.executemany("INSERT INTO eligible_dates VALUES (?)", (
                    (day.isoformat(),) for day in sorted(eligible_candidate_dates)
                ))
                date_join = "JOIN eligible_dates e ON e.date=s.date"
            cursor = connection.execute(f"""
                SELECT s.symbol,s.date,s.monthly,s.weekly,s.daily
                FROM samples s {date_join} WHERE s.version_id=? AND s.date<?
            """, (self.version_id, queries[0][0].date.isoformat()))
            while True:
                rows = cursor.fetchmany(INDEX_SCAN_CHUNK_SIZE)
                if not rows:
                    break
                if eligible_candidate_keys is not None:
                    allowed = eligible_candidate_keys([(row[0], row[1]) for row in rows])
                    rows = [row for row in rows if (row[0], row[1]) in allowed]
                if not rows:
                    continue
                matrices = _vector_matrices(rows)
                chunk_symbols = {row[0] for row in rows}
                for number, (query, _) in enumerate(queries):
                    candidate_rows, candidate_matrices = rows, matrices
                    if query.symbol in chunk_symbols:
                        lookup = positions[number]
                        current = lookup[query.date.isoformat()]
                        selected = [i for i, row in enumerate(rows) if row[0] != query.symbol or
                                    (row[1] in lookup and current - lookup[row[1]] > embargo_trading_days)]
                        if not selected:
                            continue
                        # Only same-security embargoes can change this chunk.
                        if len(selected) != len(rows):
                            candidate_rows = [rows[i] for i in selected]
                            selection = np.asarray(selected)
                            candidate_matrices = tuple(values[selection] for values in matrices)
                    distances = _matrix_distances(query.embeddings, candidate_matrices,
                                                  month_weight, week_weight, day_weight)
                    counts[number] += len(candidate_rows)
                    ranked[number].extend(_top_k_rows(distances, candidate_rows, top_k))
                    ranked[number].sort(key=lambda item: (item[0], item[1][0], item[1][1]))
                    del ranked[number][top_k:]
        elapsed = round((perf_counter() - started) * 1000, 3)
        return [(_ranked_matches(query.embeddings, rows, month_weight, week_weight, day_weight), {
            "index_candidate_count": count, "index_ms": elapsed,
            "shared_scan_queries": len(queries),
        }) for (query, _), rows, count in zip(queries, ranked, counts)]


class CompositeOfflineFeatureIndex:
    """Query multiple ready index shards as one exact logical index."""

    def __init__(self, index_paths: Sequence[str | Path]) -> None:
        paths = tuple(Path(path) for path in index_paths)
        if not paths:
            raise ValueError("至少需要一个索引分片")
        self.indexes = tuple(OfflineFeatureIndex(path) for path in paths)
        first = self.indexes[0]
        if any(
            index.model != first.model
            or index.dimension != first.dimension
            or index.model_version != first.model_version
            or index.source_hash != first.source_hash
            or index.config != first.config
            for index in self.indexes
        ):
            raise ValueError("组合索引中的模型、版本、行情快照或配置不一致")
        self.paths = paths
        self.config = first.config
        self.model = first.model
        self.dimension = first.dimension
        self.model_version = first.model_version
        self.checkpoint_sha256 = first.checkpoint_sha256
        self.version_id = "composite-" + sha256(
            "|".join(index.version_id for index in self.indexes).encode("utf-8")
        ).hexdigest()[:16]
        self.source_hash = first.source_hash
        self.symbols = tuple(sorted({symbol for index in self.indexes for symbol in index.symbols}))
        self.sample_count = sum(index.sample_count for index in self.indexes)

    @cached_property
    def sample_symbols(self) -> tuple[str, ...]:
        return tuple(sorted({symbol for index in self.indexes for symbol in index.sample_symbols}))

    def is_compatible(
        self,
        source_hash: str | None,
        config: ProjectConfig,
        *,
        price_basis: str | None = None,
    ) -> bool:
        return all(
            index.is_compatible(source_hash, config, price_basis=price_basis)
            for index in self.indexes
        )

    def search(
        self,
        query: RetrievalSample,
        market_data: MarketData,
        *,
        month_weight: float = 1.0,
        week_weight: float = 1.0,
        day_weight: float = 1.0,
        top_k: int = 20,
        embargo_trading_days: int = 0,
        eligible_candidate_dates: set[date] | None = None,
        eligible_candidate_keys: Callable[[Sequence[tuple[str, str]]], set[tuple[str, str]]] | None = None,
    ) -> tuple[list[SimilarityMatch], dict[str, int | float]]:
        started = perf_counter()
        def search_shard(
            index: OfflineFeatureIndex,
        ) -> tuple[list[SimilarityMatch], dict[str, int | float]]:
            return index.search(
                query,
                market_data,
                month_weight=month_weight,
                week_weight=week_weight,
                day_weight=day_weight,
                top_k=top_k,
                embargo_trading_days=embargo_trading_days,
                eligible_candidate_dates=eligible_candidate_dates,
                eligible_candidate_keys=eligible_candidate_keys,
            )

        with ThreadPoolExecutor(max_workers=min(4, len(self.indexes))) as executor:
            shard_results = list(executor.map(search_shard, self.indexes))

        matches: list[SimilarityMatch] = []
        candidate_count = 0
        shard_times = 0.0
        for shard_matches, diagnostics in shard_results:
            matches.extend(shard_matches)
            candidate_count += int(diagnostics.get("index_candidate_count", 0))
            shard_times += float(diagnostics.get("index_ms", 0.0))
        ranked = sorted(
            matches,
            key=lambda item: (item.distance, item.sample.symbol, item.sample.date),
        )[:top_k]
        ranked = [
            SimilarityMatch(
                rank=rank,
                sample=item.sample,
                distance=item.distance,
                monthly_distance=item.monthly_distance,
                weekly_distance=item.weekly_distance,
                daily_distance=item.daily_distance,
            )
            for rank, item in enumerate(ranked, 1)
        ]
        return ranked, {
            "index_candidate_count": candidate_count,
            "index_shard_count": len(self.indexes),
            "index_shard_ms": round(shard_times, 3),
            "index_ms": round((perf_counter() - started) * 1000, 3),
        }

    def search_many(self, queries, **options):
        if not queries:
            return []
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=min(4, len(self.indexes))) as executor:
            results = list(executor.map(lambda index: index.search_many(queries, **options), self.indexes))
        output = []
        for number in range(len(queries)):
            matches = [match for shard in results for match in shard[number][0]]
            matches.sort(key=lambda item: (item.distance, item.sample.symbol, item.sample.date))
            matches = [SimilarityMatch(rank, item.sample, item.distance, item.monthly_distance,
                                       item.weekly_distance, item.daily_distance)
                       for rank, item in enumerate(matches[:options.get("top_k", 20)], 1)]
            output.append((matches, {
                "index_candidate_count": sum(int(shard[number][1]["index_candidate_count"]) for shard in results),
                "index_shard_count": len(self.indexes), "shared_scan_queries": len(queries),
                "index_ms": round((perf_counter() - started) * 1000, 3),
            }))
        return output


def _ranked_matches(query, rows, month_weight, week_weight, day_weight):
    matches = []
    for rank, (_, row) in enumerate(rows, 1):
        sample = RetrievalSample(row[0], date.fromisoformat(row[1]), SampleEmbeddings(
            *(_unpack_vector(value) for value in row[2:])))
        total, monthly, weekly, daily = weighted_distance(
            query, sample.embeddings, month_weight=month_weight,
            week_weight=week_weight, day_weight=day_weight)
        matches.append(SimilarityMatch(rank, sample, total, monthly, weekly, daily))
    return matches


def _vector_matrices(rows):
    import numpy as np
    return tuple(np.vstack([np.frombuffer(row[column], dtype="<f4") for row in rows])
                 for column in (2, 3, 4))


def _matrix_distances(query, matrices, month_weight, week_weight, day_weight):
    import numpy as np
    monthly, weekly, daily = (1.0 - matrix @ np.asarray(vector, dtype=np.float32)
                             for matrix, vector in zip(matrices, (query.monthly, query.weekly, query.daily)))
    return ((month_weight * monthly + week_weight * weekly + day_weight * daily)
            / (month_weight + week_weight + day_weight))


def _distance_rows(
    query: SampleEmbeddings,
    rows: Sequence[tuple[str, str, bytes, bytes, bytes]],
    *,
    month_weight: float,
    week_weight: float,
    day_weight: float,
) -> Sequence[float]:
    try:
        import numpy as np
    except ImportError:
        return [
            weighted_distance(
                query,
                SampleEmbeddings(
                    monthly=_unpack_vector(row[2]),
                    weekly=_unpack_vector(row[3]),
                    daily=_unpack_vector(row[4]),
                ),
                month_weight=month_weight,
                week_weight=week_weight,
                day_weight=day_weight,
            )[0]
            for row in rows
        ]

    return _matrix_distances(query, _vector_matrices(rows), month_weight, week_weight, day_weight)


def _top_k_rows(
    distances: Sequence[float],
    rows: Sequence[tuple[str, str, bytes, bytes, bytes]],
    top_k: int,
) -> list[tuple[float, tuple[str, str, bytes, bytes, bytes]]]:
    if len(distances) <= top_k:
        return list(zip(distances, rows))
    try:
        import numpy as np
    except ImportError:
        return sorted(
            zip(distances, rows), key=lambda item: (item[0], item[1][0], item[1][1])
        )[:top_k]

    values = np.asarray(distances)
    threshold = np.partition(values, top_k - 1)[top_k - 1]
    candidates = np.flatnonzero(values <= threshold)
    return sorted(
        ((float(values[index]), rows[int(index)]) for index in candidates),
        key=lambda item: (item[0], item[1][0], item[1][1]),
    )[:top_k]


def _insert_batches(
    connection: sqlite3.Connection,
    sample_rows: Sequence[tuple[object, ...]],
    label_rows: Sequence[tuple[object, ...]],
) -> int:
    connection.executemany(
        """
        INSERT OR REPLACE INTO samples
            (version_id, symbol, date, monthly, weekly, daily)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        sample_rows,
    )
    connection.executemany(
        """
        INSERT OR REPLACE INTO return_labels
            (version_id, symbol, date, base_close, return_1, return_5, return_10, return_20)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        label_rows,
    )
    return len(sample_rows)


def _pack_vector(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _unpack_vector(value: bytes) -> tuple[float, ...]:
    if len(value) % 4:
        raise ValueError("离线向量 BLOB 长度不是 float32 的整数倍")
    return struct.unpack(f"<{len(value) // 4}f", value)


def _index_config(
    config: ProjectConfig,
    *,
    model: str = "colproj",
    dimension: int | None = None,
    price_basis: str | None = None,
) -> dict[str, object]:
    return {
        "monthly_period": config.monthly_period,
        "weekly_period": config.weekly_period,
        "daily_window": config.daily_window,
        "future_chart_window": config.future_chart_window,
        "chart_size": list(config.chart_size),
        "future_horizons": list(config.future_horizons),
        "price_basis": price_basis or config.price_basis,
        "model": model,
        "dimension": dimension if dimension is not None else config.chart_width,
    }


def _version_id(
    config: ProjectConfig,
    symbols: Sequence[str],
    *,
    source_hash: str | None = None,
    price_basis: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "config": _index_config(config, price_basis=price_basis),
            "source_hash": source_hash or "",
            "symbols": list(symbols),
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return f"colproj-{sha256(payload).hexdigest()[:16]}"
