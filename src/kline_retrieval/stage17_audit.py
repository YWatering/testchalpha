"""Read-only coverage and saved-CNN provenance audits; not strategy results."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .charts import build_query_charts
from .config import DEFAULT_CONFIG
from .market_data import MarketData, MarketDataError
from .stage15_weekly import build_weekly_schedule, load_market_dates
from .stage17_prediction import readonly


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_saved_training(manifest: dict, training: dict, payload: dict, evaluation: dict) -> dict:
    """Check saved artifacts, without inferring that validation entered gradients."""
    digest = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if (training.get("manifest_hash") != digest or payload.get("manifest_hash") != digest
            or payload.get("source_hash") != manifest["source_hash"]
            or training.get("model_version") != manifest["model_version"]
            or payload.get("model_version") != manifest["model_version"]
            or payload.get("history") != training.get("history")):
        raise ValueError("saved checkpoint/training/split provenance mismatch")
    splits, all_keys = {}, set()
    for name in ("train", "validation", "test"):
        items = manifest["splits"][name]
        keys = {(row["symbol"], date.fromisoformat(row["date"])) for row in items}
        if not keys or len(keys) != len(items) or keys & all_keys:
            raise ValueError("empty, duplicate or overlapping saved splits")
        all_keys.update(keys)
        splits[name] = {
            "sample_count": len(keys), "symbol_count": len({symbol for symbol, _ in keys}),
            "symbols": sorted({symbol for symbol, _ in keys}),
            "first_date": min(day for _, day in keys).isoformat(),
            "last_date": max(day for _, day in keys).isoformat(),
        }
    if (training.get("train_samples") != splits["train"]["sample_count"]
            or splits["train"]["last_date"] > manifest["cutoffs"]["train_last_date"]
            or splits["validation"]["first_date"] <= manifest["cutoffs"]["train_last_date"]
            or splits["validation"]["last_date"] > manifest["cutoffs"]["validation_last_date"]
            or splits["test"]["first_date"] <= manifest["cutoffs"]["validation_last_date"]):
        raise ValueError("saved split boundaries/count mismatch")
    epochs = payload["training_config"]["epochs"]
    if [row["epoch"] for row in training["history"]] != list(range(1, epochs + 1)):
        raise ValueError("saved epoch history mismatch")
    if evaluation.get("source_hash") != manifest["source_hash"]:
        raise ValueError("evaluation source mismatch")
    evaluation_counts = {model: Counter() for model in ("colproj", "cnn")}
    for row in evaluation["queries"]:
        query_date = date.fromisoformat(row["query"]["date"])
        for model, counts in evaluation_counts.items():
            for key in row[model]:
                sample_date = date.fromisoformat(key.rsplit(":", 1)[1])
                counts["matches"] += 1
                counts["same_or_later_date"] += sample_date >= query_date
                counts["strictly_later_date"] += sample_date > query_date
    return {
        "status": "saved_artifacts_consistent_time_acceptance_pending",
        "manifest_hash": digest, "training_source_hash": manifest["source_hash"],
        "model_version": manifest["model_version"], "splits": splits,
        "saved_epochs": epochs, "training_config": payload["training_config"],
        "current_training_code": {
            "gradient_split": "train_only", "uses_validation_for_early_stopping": False,
            "selection": "final_fixed_epoch_checkpoint",
            "evidence_scope": "current_source_inspection_not_attested_historical_execution",
        },
        "old_evaluation": {
            "query_count": len(evaluation["queries"]),
            "match_date_counts": {key: dict(value) for key, value in evaluation_counts.items()},
            "predictive_oos_evidence": False,
            "reason": "same_or_future_candidates_and_no_label_availability_audit",
        },
        "formal_time_qualification_accepted": False,
        "limitations": [
            "Split construction required future-20 observations and used the full date universe for cutoffs.",
            "Only train keys enter the current gradient loop; validation end date is not training end date.",
            "Historical run commit, model selection timing and pre-study freeze are not attested.",
            "The reused checkpoint was not retrained on the latest reconstructed-price source.",
            "No new split validation or retraining was performed by this audit.",
        ],
    }


def requested_index_keys(root: Path, contract: dict, keys: set[tuple[str, str]]) -> dict:
    """Inspect exact keys only, not millions of vector blobs or approximate matches."""
    result = {}
    for model, name in contract["index_manifests"].items():
        manifest_path = root / name
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        found = set()
        for relative in manifest["indexes"]:
            with readonly(manifest_path.parent / relative) as connection:
                versions = connection.execute(
                    "SELECT version_id, source_hash, model, status FROM feature_versions"
                ).fetchall()
                if (len(versions) != 1 or versions[0][1:] !=
                        (contract["reconstructed_source_hash"], model, "ready")):
                    raise ValueError("index key audit: source/model/version mismatch")
                connection.execute("PRAGMA temp_store=MEMORY")
                connection.execute("CREATE TEMP TABLE requested(symbol TEXT,date TEXT,PRIMARY KEY(symbol,date))")
                connection.executemany("INSERT INTO requested VALUES (?,?)", sorted(keys))
                rows = set(connection.execute("""
                    SELECT s.symbol,s.date FROM requested k CROSS JOIN samples s
                    ON s.version_id=? AND s.symbol=k.symbol AND s.date=k.date
                """, (versions[0][0],)))
                if rows & found:
                    raise ValueError("index key audit: duplicate keys across shards")
                found.update(rows)
        result[model] = found
    return result


def coverage_rows(database: Path, pool: list[dict], index_keys: dict, *, config=DEFAULT_CONFIG):
    """Render every available query, independently of its future actual label."""
    by_symbol = defaultdict(list)
    for row in pool:
        if row["membership_status"] != "reverse_derived_candidate_not_accepted":
            raise ValueError("coverage audit requires the explicitly unaccepted candidate pool")
        by_symbol[row["symbol"]].append(row)
    with readonly(database) as connection:
        days = load_market_dates(connection)
    schedules = {item.signal_date.isoformat(): item for item in build_weekly_schedule(
        days, start_date=days[0], end_date=days[-1]
    )}
    for symbol, members in sorted(by_symbol.items()):
        market, load_error = None, ""
        try:
            market = MarketData.from_sqlite(database, symbols=(symbol,), price_basis="reconstructed")
        except MarketDataError as exc:
            load_error = type(exc).__name__
        positions = ({day.isoformat(): i for i, day in enumerate(market.dates(symbol))}
                     if market is not None else {})
        with readonly(database) as connection:
            raw = {row[0]: row[1:] for row in connection.execute(
                "SELECT date,open,close,amount FROM daily_bars WHERE symbol=? ORDER BY date", (symbol,)
            )}
        for member in members:
            day = member["signal_date"]
            schedule = schedules[day]
            key = (symbol, day)
            reason, rendered = load_error, False
            if market is not None:
                try:
                    charts = build_query_charts(market, symbol, day, config)
                    rendered = all(image.width == config.chart_size[0]
                                   and image.height == config.chart_size[1]
                                   and 0 < image.black_pixel_count < image.width * image.height
                                   for image in charts.as_dict().values())
                    if not rendered:
                        reason = "blank_or_invalid_chart"
                except (MarketDataError, ValueError) as exc:
                    reason = type(exc).__name__
            entry = raw.get(schedule.entry_date.isoformat()) if schedule.entry_date else None
            exit_bar = raw.get(schedule.exit_date.isoformat()) if schedule.exit_date else None
            label_available = bool(entry and exit_bar and all(
                value is not None and math.isfinite(value) and value > 0
                for value in (entry[0], entry[2], exit_bar[1], exit_bar[2])
            ))
            future_count = len(positions) - positions[day] - 1 if day in positions else None
            missing_key_reason = ""
            if rendered and any(key not in index_keys[model] for model in ("colproj", "cnn")):
                missing_key_reason = ("future20_builder_requirement" if future_count < max(config.future_horizons)
                                      else "unexplained_requires_review")
            yield {
                "symbol": symbol, "signal_date": day,
                "membership_status": member["membership_status"],
                "raw_signal_bar_present": day in raw,
                "query_charts_valid": rendered, "query_error": reason,
                "colproj_index_key_present": key in index_keys["colproj"],
                "cnn_index_key_present": key in index_keys["cnn"],
                "query_features_can_be_built": rendered,
                "future_observations_in_snapshot": future_count,
                "missing_index_key_reason": missing_key_reason,
                "query_future_label_available": label_available,
                "entry_qualification": ("pending_market_calendar" if schedule.entry_date is None else
                                        "eligible" if member["eligible_for_entry"] == "True" else "known_removal"),
            }


def summarize_coverage(rows: list[dict]) -> dict:
    flags = ("raw_signal_bar_present", "query_charts_valid", "colproj_index_key_present",
             "cnn_index_key_present", "query_features_can_be_built", "query_future_label_available")
    summary = {"stock_weeks": len(rows), "symbols": len({row["symbol"] for row in rows}),
               **{key: sum(row[key] for row in rows) for key in flags},
               "query_errors": dict(Counter(row["query_error"] for row in rows if row["query_error"])),
               "entry_qualification": dict(Counter(row["entry_qualification"] for row in rows)),
               "missing_index_key_reasons": dict(Counter(row["missing_index_key_reason"] for row in rows if row["missing_index_key_reason"])),
               "index_key_disagreements": sum(row["colproj_index_key_present"] != row["cnn_index_key_present"] for row in rows),
               "renderable_but_missing_both_index_keys": sum(row["query_charts_valid"] and not
                   row["colproj_index_key_present"] and not row["cnn_index_key_present"] for row in rows)}
    return summary


def read_candidate_pool(root: Path, contract: dict) -> tuple[list[dict], dict]:
    audit = json.loads((root / "research/stage17/candidate_membership_audit.json").read_text(encoding="utf-8"))
    pool_path = (root / audit["weekly_pool_file"]).resolve()
    if (not pool_path.is_relative_to(root / "data/processed/stage17")
            or audit.get("historical_pool_accepted") is not False
            or audit["raw_source_hash"] != contract["raw_source_hash"]
            or audit["reconstructed_source_hash"] != contract["reconstructed_source_hash"]
            or file_hash(pool_path) != audit["weekly_pool_sha256"]):
        raise ValueError("candidate coverage input binding mismatch")
    with pool_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = {(row["symbol"], row["signal_date"]) for row in rows}
    counts = Counter(row["signal_date"] for row in rows)
    if len(keys) != len(rows) or not rows or any(count != 300 for count in counts.values()):
        raise ValueError("duplicate or non-300 candidate membership rows")
    return rows, audit
