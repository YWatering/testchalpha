"""Audit completed paired shards without changing databases or manifests."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path


def connect_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def manifest_paths(path: Path) -> dict[str, Path]:
    entries = json.loads(path.read_text(encoding="utf-8"))["indexes"]
    paths = {Path(entry).stem: path.parent / entry for entry in entries}
    if len(paths) != len(entries):
        raise ValueError(f"Duplicate shard IDs in {path}")
    return paths


def verify_indexes(database: Path, colproj: Path, cnn: Path) -> dict[str, object]:
    with closing(connect_readonly(database)) as source:
        meta = dict(source.execute("SELECT key, value FROM dataset_meta"))
        if meta.get("price_basis") != "return_reconstructed_v1":
            raise ValueError("Candidate database is not using reconstructed prices")
        source_hash = meta["reconstructed_source_hash"]
        expected = dict(source.execute("SELECT symbol, valid_sample_count FROM universe_symbols"))
        batches = {
            row[0]: json.loads(row[1])
            for row in source.execute("SELECT batch_id, symbols_json FROM universe_batches")
        }

    manifests = {"colproj": manifest_paths(colproj), "cnn": manifest_paths(cnn)}
    paired_ids = sorted(set(manifests["colproj"]) & set(manifests["cnn"]))
    reports = []
    covered: set[str] = set()
    checkpoint_hash = None
    for batch_id in paired_ids:
        symbols = batches[batch_id]
        if covered.intersection(symbols):
            raise ValueError(f"Repeated symbols across shards: {batch_id}")
        covered.update(symbols)
        models = {}
        for model in ("colproj", "cnn"):
            path = manifests[model][batch_id]
            with closing(connect_readonly(path)) as connection:
                integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
                if integrity != ["ok"]:
                    raise ValueError(f"Integrity failure: {path}: {integrity}")
                versions = connection.execute(
                    "SELECT version_id, source_hash, config_json, symbols_json, model, "
                    "dimension, status, sample_count FROM feature_versions"
                ).fetchall()
                if len(versions) != 1:
                    raise ValueError(f"Expected exactly one version: {path}")
                version, actual_hash, config_json, symbols_json, actual_model, dimension, status, count = versions[0]
                config = json.loads(config_json)
                wanted_dimension = 64 if model == "colproj" else 128
                if (
                    actual_hash != source_hash or actual_model != model or status != "ready"
                    or dimension != wanted_dimension or config.get("price_basis") != "reconstructed"
                    or config.get("model") != model or config.get("dimension") != wanted_dimension
                    or config.get("chart_size") != [64, 64]
                    or config.get("future_horizons") != [1, 5, 10, 20]
                    or config.get("future_chart_window") != 20
                    or [config.get(k) for k in ("monthly_period", "weekly_period", "daily_window")] != [20, 5, 20]
                    or json.loads(symbols_json) != symbols
                ):
                    raise ValueError(f"Version/configuration mismatch: {path}")
                if model == "cnn":
                    current_checkpoint = config.get("checkpoint_sha256")
                    if not current_checkpoint or checkpoint_hash not in (None, current_checkpoint):
                        raise ValueError(f"CNN checkpoint mismatch: {path}")
                    checkpoint_hash = current_checkpoint
                actual_counts = dict(connection.execute("SELECT symbol, COUNT(*) FROM samples GROUP BY symbol"))
                wanted_counts = {symbol: expected[symbol] for symbol in symbols if expected[symbol]}
                if actual_counts != wanted_counts or count != sum(wanted_counts.values()):
                    raise ValueError(f"Sample coverage mismatch: {path}")
                invalid = connection.execute(
                    "SELECT COUNT(*) FROM samples WHERE version_id != ? OR length(monthly) != ? "
                    "OR length(weekly) != ? OR length(daily) != ?",
                    (version, dimension * 4, dimension * 4, dimension * 4),
                ).fetchone()[0]
                label_count = connection.execute("SELECT COUNT(*) FROM return_labels").fetchone()[0]
                joined = connection.execute(
                    "SELECT COUNT(*) FROM samples s JOIN return_labels l "
                    "ON s.version_id=l.version_id AND s.symbol=l.symbol AND s.date=l.date"
                ).fetchone()[0]
                if invalid or label_count != count or joined != count:
                    raise ValueError(f"Vector/label coverage mismatch: {path}")
                models[model] = {"version_id": version, "sample_count": count, "integrity": "ok"}

        # Ordered cursors keep exact label comparison bounded in memory.
        query = "SELECT symbol,date,base_close,return_1,return_5,return_10,return_20 FROM return_labels ORDER BY symbol,date"
        with closing(connect_readonly(manifests["colproj"][batch_id])) as left, closing(
            connect_readonly(manifests["cnn"][batch_id])
        ) as right:
            if any(a != b for a, b in zip_longest(left.execute(query), right.execute(query))):
                raise ValueError(f"Paired return labels differ: {batch_id}")
        reports.append({"batch_id": batch_id, "configured_symbols": len(symbols),
                        "effective_symbols": sum(expected[s] > 0 for s in symbols),
                        "sample_count": models["colproj"]["sample_count"], "models": models,
                        "paired_labels_identical": True})
        print(f"verified {batch_id}: {reports[-1]['sample_count']}", flush=True)

    complete = set(paired_ids) == set(batches) == set(manifests["colproj"]) == set(manifests["cnn"])
    if complete and covered != set(expected):
        raise ValueError("Final symbol coverage does not match candidate universe")
    return {
        "format": "stage16-paired-index-audit-v1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_hash": source_hash, "checkpoint_sha256": checkpoint_hash,
        "status": "complete" if complete else "partial", "total_batches": len(batches),
        "verified_batches": len(reports), "universe_symbols": len(expected),
        "expected_effective_symbols": sum(n > 0 for n in expected.values()),
        "expected_samples": sum(expected.values()), "configured_symbols": len(covered),
        "effective_symbols": sum(expected[s] > 0 for s in covered),
        "sample_count_per_model": sum(r["sample_count"] for r in reports),
        "remaining_batches": sorted(set(batches) - set(paired_ids)),
        "checks": ["sqlite_integrity", "snapshot_and_configuration", "per_symbol_sample_counts",
                   "vector_lengths", "sample_label_key_coverage", "exact_paired_return_labels"],
        "batches": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("tmp/stage16_candidate.sqlite3"))
    parser.add_argument("--colproj-manifest", type=Path, default=Path("data/processed/stage16_colproj.json"))
    parser.add_argument("--cnn-manifest", type=Path, default=Path("data/processed/stage16_cnn.json"))
    parser.add_argument("--output", type=Path, default=Path("research/stage16/paired_index_audit.json"))
    args = parser.parse_args()
    report = verify_indexes(args.database, args.colproj_manifest, args.cnn_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"{report['status']}: {report['verified_batches']}/{report['total_batches']} batches; {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
