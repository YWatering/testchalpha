"""Check the pinned stage-sixteen inputs for stage-seventeen research, read-only."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Sequence


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def verify_inputs(contract: dict, root: Path) -> dict:
    if contract.get("format") != "stage17-input-contract-v1":
        raise ValueError("unsupported stage17 input contract")
    if contract.get("old_database_fallback_allowed") is not False:
        raise ValueError("old-database fallback must be explicitly disabled")
    with _connect(root / contract["database"]) as connection:
        metadata = dict(connection.execute(
            "SELECT key, value FROM dataset_meta WHERE key IN "
            "('source_hash', 'reconstructed_source_hash', 'price_basis')"
        ))
        for key, expected in (
            ("source_hash", contract["raw_source_hash"]),
            ("reconstructed_source_hash", contract["reconstructed_source_hash"]),
            ("price_basis", contract["price_basis"]),
        ):
            if metadata.get(key) != expected:
                raise ValueError(f"database {key} mismatch; no fallback allowed")
        rows, symbols, start, end = connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT symbol), MIN(date), MAX(date) FROM daily_bars"
        ).fetchone()
        actual = (rows, symbols, start, end)
        expected = tuple(contract[key] for key in (
            "expected_rows", "expected_symbols", "data_start_date", "data_end_date"
        ))
        if actual != expected:
            raise ValueError(f"database coverage mismatch: {actual!r} != {expected!r}")
    if set(contract["index_manifests"]) != {"colproj", "cnn"}:
        raise ValueError("both colproj and cnn manifests are required")
    indexes = {}
    for model, manifest_name in contract["index_manifests"].items():
        manifest_path = root / manifest_name
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_format = ("kline-cnn-index-manifest-v1" if model == "cnn"
                           else "kline-index-manifest-v1")
        if manifest.get("format") != expected_format:
            raise ValueError(f"{model}: unsupported manifest")
        if model == "cnn" and manifest.get("source_hash") != contract["reconstructed_source_hash"]:
            raise ValueError("cnn: manifest source hash mismatch")
        paths = [(manifest_path.parent / name).resolve() for name in manifest["indexes"]]
        if (len(paths) != contract["expected_batches_per_model"]
                or len(set(paths)) != len(paths)):
            raise ValueError(f"{model}: shard count mismatch or duplicate path")
        sample_count = 0
        for path in paths:
            with _connect(path) as connection:
                versions = connection.execute(
                    "SELECT source_hash, model, status, sample_count FROM feature_versions"
                ).fetchall()
            if len(versions) != 1:
                raise ValueError(f"{model}: expected one version in {path}")
            source_hash, stored_model, status, count = versions[0]
            if (source_hash != contract["reconstructed_source_hash"]
                    or stored_model != model or status != "ready"):
                raise ValueError(f"{model}: shard source/model/status mismatch in {path}")
            sample_count += count
        if sample_count != contract["expected_samples_per_model"]:
            raise ValueError(f"{model}: sample count mismatch")
        indexes[model] = {"verified_shard_metadata": len(paths), "samples": sample_count}
    return {
        "format": "stage17-input-check-v1",
        "status": "input_metadata_verified",
        "database": contract["database"],
        "raw_source_hash": contract["raw_source_hash"],
        "reconstructed_source_hash": contract["reconstructed_source_hash"],
        "rows": rows,
        "symbols": symbols,
        "data_start_date": start,
        "data_end_date": end,
        "indexes": indexes,
        "formal_website_modified": False,
        "backtest_performed": False,
        "limitations": contract["limitations"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--contract", type=Path,
                        default=Path("research/stage17/input_contract.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        contract = json.loads((root / args.contract).read_text(encoding="utf-8"))
        if args.output is not None:
            output = (root / args.output).resolve()
            # An audit output must never overwrite an input, even through a symlink.
            inputs = {(root / args.contract).resolve(), (root / contract["database"]).resolve()}
            for name in contract["index_manifests"].values():
                manifest_path = root / name
                inputs.add(manifest_path.resolve())
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                inputs.update((manifest_path.parent / path).resolve()
                              for path in manifest["indexes"])
            if output in inputs:
                raise ValueError("audit output cannot overwrite an input")
        result = verify_inputs(contract, root)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"stage17 input verification failed: {exc}")
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
