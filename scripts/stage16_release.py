"""Prepare, gate and atomically select a local Stage 16 serving profile.

Selecting a profile does not rewrite market databases or restart a running API.
Profiles and active pointers belong in ignored local storage, not public Git.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from verify_stage16_indexes import connect_readonly, manifest_paths, verify_indexes

FORMAT = "stage16-serving-profile-v1"
REVIEW_KEYS = ("st_filter", "return_rate", "raw_prices", "extreme_scales", "old_only_symbols")
SERVING_CONTRACT = {
    "KLINE_PRICE_BASIS": "reconstructed", "KLINE_ANN_INDEX_PATH": "", "KLINE_CNN_ANN_INDEX_PATH": "",
    "KLINE_CHART_WIDTH": "64", "KLINE_CHART_HEIGHT": "64",
    "KLINE_MONTHLY_PERIOD": "20", "KLINE_WEEKLY_PERIOD": "5", "KLINE_DAILY_WINDOW": "20",
    "KLINE_FUTURE_CHART_WINDOW": "20", "KLINE_FUTURE_HORIZONS": "1,5,10,20",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    before = path.stat()
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"File changed during hashing: {path}")
    return hasher.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def require_checkpointed(path: Path) -> None:
    wal = Path(str(path) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Uncheckpointed SQLite WAL; stop writers and checkpoint first: {path}")


def review_blockers(review: dict, source_hash: str) -> list[str]:
    blockers = []
    if review.get("source_hash") != source_hash:
        blockers.append("review_source_hash_mismatch")
    for key in REVIEW_KEYS:
        item = review.get("checks", {}).get(key, {})
        if item.get("status") != "confirmed" or not str(item.get("evidence", "")).strip():
            blockers.append(key)
    return blockers


def prepare(database: Path, colproj: Path, cnn: Path, checkpoint: Path, api_audit: Path,
            review_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a versioned profile: {output}")
    paths = [database, colproj, cnn, checkpoint, api_audit, review_path]
    paths.extend(path for manifest in (colproj, cnn) for path in manifest_paths(manifest).values())
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if output.resolve() in paths:
        raise ValueError("Profile cannot overwrite a release input")
    # Hash before and after the audit so its findings are bound to unchanged
    # on-disk inputs, including the checkpoint and every full shard file.
    fingerprints = {}
    for path in paths:
        if path.suffix in {".sqlite3", ".sqlite", ".db"}:
            require_checkpointed(path)
        fingerprints[str(path)] = digest(path)
    audit = verify_indexes(database, colproj, cnn)
    if audit["status"] != "complete":
        raise ValueError("Full paired-index verification is incomplete")
    if fingerprints[str(checkpoint.resolve())] != audit["checkpoint_sha256"]:
        raise ValueError("CNN checkpoint bytes do not match audited indexes")
    api = read_json(api_audit)
    if (api.get("status") != "passed" or api.get("source_hash") != audit["source_hash"]
            or api.get("universe_symbols") != audit["universe_symbols"]
            or api.get("effective_symbols") != audit["effective_symbols"]):
        raise ValueError("Candidate API evidence does not match the audited snapshot")
    with closing(connect_readonly(database)) as connection:
        metadata = dict(connection.execute("SELECT key,value FROM dataset_meta"))
    blockers = review_blockers(read_json(review_path), audit["source_hash"])
    for path in paths:
        if path.suffix in {".sqlite3", ".sqlite", ".db"}:
            require_checkpointed(path)
        if digest(path) != fingerprints[str(path)]:
            raise ValueError(f"Release input changed during validation: {path}")
    profile = {
        "format": FORMAT, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_hash": audit["source_hash"], "raw_source_hash": metadata.get("source_hash"),
        "review_path": str(review_path.resolve()), "fingerprints": fingerprints,
        "index_audit": audit, "blockers_at_preparation": blockers,
        "environment": {
            "KLINE_DATA_PATH": str(database.resolve()),
            "KLINE_INDEX_PATH": str(colproj.resolve()), "KLINE_CNN_INDEX_PATH": str(cnn.resolve()),
            "KLINE_CNN_CHECKPOINT_PATH": str(checkpoint.resolve()), "KLINE_ACTIVE_SYMBOLS": "000001",
            "KLINE_RETRIEVAL_CACHE_PATH": str(output.resolve().with_suffix(".cache.sqlite3")),
            **SERVING_CONTRACT,
        },
    }
    atomic_json(output, profile)
    return profile


def check(profile_path: Path) -> dict:
    profile = read_json(profile_path)
    if profile.get("format") != FORMAT:
        raise ValueError("Unsupported release profile")
    if any(profile["environment"].get(key) != value for key, value in SERVING_CONTRACT.items()):
        raise ValueError("Serving configuration differs from the audited chart/price contract")
    fingerprints = profile["fingerprints"]
    for key in ("KLINE_DATA_PATH", "KLINE_INDEX_PATH", "KLINE_CNN_INDEX_PATH", "KLINE_CNN_CHECKPOINT_PATH"):
        if profile["environment"][key] not in fingerprints:
            raise ValueError(f"Unbound serving path: {key}")
    if profile["review_path"] not in fingerprints:
        raise ValueError("Unbound source review")
    for key in ("KLINE_INDEX_PATH", "KLINE_CNN_INDEX_PATH"):
        for path in manifest_paths(Path(profile["environment"][key])).values():
            if str(path.resolve()) not in fingerprints:
                raise ValueError(f"Unbound shard path: {path}")
    for name, expected in fingerprints.items():
        path = Path(name)
        if path.suffix in {".sqlite3", ".sqlite", ".db"}:
            require_checkpointed(path)
        if digest(path) != expected:
            raise ValueError(f"Release input hash mismatch: {path}")
    blockers = review_blockers(read_json(Path(profile["review_path"])), profile["source_hash"])
    return {"status": "blocked" if blockers else "ready", "source_hash": profile["source_hash"],
            "blockers": blockers, "profile": str(profile_path.resolve())}


@contextmanager
def pointer_lock(active: Path):
    active.parent.mkdir(parents=True, exist_ok=True)
    with active.with_suffix(active.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def checked_pointer(pointer: dict) -> Path:
    profile = Path(pointer["profile"])
    if digest(profile) != pointer["sha256"]:
        raise ValueError("Serving profile changed after activation")
    status = check(profile)
    if status["status"] != "ready":
        raise ValueError(f"Release is blocked: {', '.join(status['blockers'])}")
    return profile


def activate(profile: Path, active: Path) -> dict:
    if active.resolve() == profile.resolve():
        raise ValueError("Active pointer must not overwrite its profile")
    with pointer_lock(active):
        pointer = {"profile": str(profile.resolve()), "sha256": digest(profile)}
        checked_pointer(pointer)
        if active.exists():
            previous = read_json(active)
            if previous == pointer:
                return {"status": "already_active", **pointer}
            # A missing/deleted previous index is not a valid rollback target.
            checked_pointer(previous)
            atomic_json(active.with_suffix(active.suffix + ".previous"), previous)
        atomic_json(active, pointer)
    return {"status": "activated_restart_required", **pointer}


def restore(active: Path) -> dict:
    with pointer_lock(active):
        previous = read_json(active.with_suffix(active.suffix + ".previous"))
        checked_pointer(previous)
        atomic_json(active, previous)
    return {"status": "restored_restart_required", **previous}


def serving_environment(profile_path: Path) -> dict[str, str]:
    profile = read_json(profile_path)
    # Do not inherit old ANN, chart or data settings from a caller's shell.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("KLINE_")}
    environment.update(profile["environment"])
    return environment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--database", type=Path, default=Path("tmp/stage16_candidate.sqlite3"))
    preparation.add_argument("--colproj", type=Path, default=Path("data/processed/stage16_colproj.json"))
    preparation.add_argument("--cnn", type=Path, default=Path("data/processed/stage16_cnn.json"))
    preparation.add_argument("--checkpoint", type=Path, default=Path("data/processed/cnn_stage11/cnn_stage11.pt"))
    preparation.add_argument("--api-audit", type=Path, default=Path("research/stage16/expanded_api_audit.json"))
    preparation.add_argument("--review", type=Path, default=Path("research/stage16/发布口径确认.json"))
    preparation.add_argument("--output", type=Path, required=True)
    for name in ("check", "activate", "restore", "serve"):
        command = commands.add_parser(name)
        if name in ("check", "activate"):
            command.add_argument("--profile", type=Path, required=True)
        if name == "check":
            command.add_argument("--report", type=Path)
        if name != "check":
            command.add_argument("--active", type=Path, default=Path("data/processed/active_release.json"))
        if name == "serve":
            command.add_argument("--host", default="127.0.0.1")
            command.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            profile = prepare(args.database, args.colproj, args.cnn, args.checkpoint,
                              args.api_audit, args.review, args.output)
            result = {"status": "blocked" if profile["blockers_at_preparation"] else "ready",
                      "profile": str(args.output), "blockers": profile["blockers_at_preparation"]}
        elif args.command == "check":
            result = check(args.profile)
            if args.report:
                profile = read_json(args.profile)
                if args.report.resolve() == args.profile.resolve() or str(args.report.resolve()) in profile["fingerprints"]:
                    raise ValueError("Report cannot overwrite a profile or release input")
                atomic_json(args.report, {
                    "format": "stage16-release-preflight-v1",
                    "audited_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": result["status"], "blockers": result["blockers"],
                    "source_hash": result["source_hash"],
                    "fingerprinted_files": len(profile["fingerprints"]),
                    "verified_batches": profile["index_audit"]["verified_batches"],
                    "sample_count_per_model": profile["index_audit"]["sample_count_per_model"],
                    "activation_performed_by_check": False,
                })
        elif args.command == "activate":
            result = activate(args.profile, args.active)
        elif args.command == "restore":
            result = restore(args.active)
        else:
            profile = checked_pointer(read_json(args.active))
            return subprocess.call(
                [sys.executable, "-m", "uvicorn", "kline_retrieval.api:app", "--host", args.host, "--port", str(args.port)],
                env=serving_environment(profile), cwd=Path(__file__).resolve().parents[1],
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result["status"] == "blocked" else 0
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Release refused: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
