"""Verify Stage 17 historical CSI300 membership and materialize formal intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kline_retrieval.stage17_membership import SHANGHAI, load_universe
from kline_retrieval.stage17_membership_verification import (
    ARCHIVE_SPECS, ArchiveCollector, build_intervals, compare_candidate_pool,
    materialize_weekly_pool, parse_official_xlsx, replay_state, sha256,
    verify_snapshots, write_intervals,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    research = root / "research/stage17"
    try:
        ledger = json.loads((research / "official_change_ledger.json").read_text(encoding="utf-8"))
        candidate = json.loads((research / "candidate_membership_audit.json").read_text(encoding="utf-8"))
        collector = ArchiveCollector(root)
        snapshots = [collector.collect(spec) for spec in ARCHIVE_SPECS]
        baseline_snapshot = snapshots[0]
        baseline_date = date.fromisoformat(baseline_snapshot["snapshot_date"])
        baseline = baseline_snapshot["members"]
        if set(baseline) != set(candidate["baseline_symbols"]):
            raise ValueError("independent January 2024 baseline differs from the reverse-derived pool")
        snapshot_audit = verify_snapshots(baseline, ledger, snapshots,
                                          baseline_date=baseline_date)

        probe = json.loads((research / "membership_source_probe.json").read_text(encoding="utf-8"))
        official = next(row for row in probe["sources"]
                        if row["source"] == "csindex_official_snapshot")
        official_path = root / official["local_file"]
        if hashlib.sha256(official_path.read_bytes()).hexdigest() != official["sha256"]:
            raise ValueError("current official snapshot hash mismatch")
        anchor_date, anchor = parse_official_xlsx(official_path.read_bytes())
        expected_anchor = replay_state(baseline, ledger, baseline_date=baseline_date,
                                       as_of=anchor_date)
        if set(anchor) != set(expected_anchor):
            raise ValueError("current official snapshot differs from the verified event replay")

        baseline_commit = datetime.fromisoformat(baseline_snapshot["committed_at"])
        baseline_session = baseline_date + timedelta(days=1)
        while baseline_session.weekday() >= 5:
            baseline_session += timedelta(days=1)
        records = build_intervals(
            baseline, ledger, baseline_session=baseline_session,
            baseline_announced_at=baseline_commit.astimezone(SHANGHAI),
            coverage_end=date(2026, 11, 27),
            baseline_source=f"yfiua-archive:{baseline_snapshot['commit_sha']}",
        )
        membership = research / "membership"
        intervals = membership / "intervals.csv"
        provenance = membership / "provenance.json"
        weekly_pool = membership / "weekly_pool.csv"
        write_intervals(intervals, records)
        intervals_hash = hashlib.sha256(intervals.read_bytes()).hexdigest()
        validation = {
            "format": "stage17-membership-validation-v1",
            "status": "historical_membership_verified_secondary_baseline_market_coverage_pending",
            "baseline_verified": True,
            "regular_and_temporary_changes_verified": True,
            "historical_pool_accepted": True,
            "formal_backtest_performed": False,
            "baseline_snapshot_date": str(baseline_date),
            "baseline_commit": baseline_snapshot["commit_sha"],
            "official_anchor_date": str(anchor_date),
            "independent_snapshot_checks": snapshot_audit,
            "independent_snapshot_count": len(snapshot_audit),
            "official_event_count": len([row for row in ledger["events"] if row.get("effective_from")]),
            "interval_count": len(records),
            "limitations": [
                "Archived copies are independent cross-checks, while official CSI announcements remain the event authority.",
                "The January 2024 independent baseline was contemporaneously archived from the secondary WGLH source, not directly from an official CSI file.",
                "The wider monthly archive contains known stale months and is not treated as an authoritative historical series.",
                "Membership verification does not repair missing OHLC data for 600745 or add dividend and share-adjustment total returns.",
                "Formal strategy acceptance remains pending market coverage, corporate actions and historical execution rules.",
            ],
        }
        validation_path = research / "membership_validation.json"
        validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        provenance_payload = {
            "format": "stage17-membership-provenance-v1", "index_code": "000300",
            "status": "verified_historical_intervals", "coverage_start": "2024-01-05",
            "coverage_end": "2026-11-27", "baseline_verified": True,
            "regular_and_temporary_changes_verified": True,
            "intervals_sha256": intervals_hash,
            "source_evidence": [
                "research/stage17/official_membership_evidence.json",
                "research/stage17/official_all_topics_evidence.json",
                "research/stage17/official_change_ledger.json",
                "research/stage17/membership_validation.json",
            ],
            "formal_backtest_performed": False,
        }
        provenance.write_text(json.dumps(provenance_payload, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
        universe = load_universe(intervals, provenance)
        coverage = materialize_weekly_pool(universe, research / "market_calendar.csv", weekly_pool)
        comparison = compare_candidate_pool(
            root / candidate["weekly_pool_file"], weekly_pool)
        if not comparison["exact_match"]:
            raise ValueError("formal historical pool differs from the pool used by the candidate preview")
        coverage.update({"format": "stage17-weekly-membership-v1",
                         "historical_pool_accepted": True,
                         "market_data_and_prediction_coverage_checked": False,
                         "backtest_performed": False,
                         "candidate_preview_membership_comparison": comparison})
        (membership / "coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        validation["formal_weekly_pool_sha256"] = coverage["weekly_pool_sha256"]
        validation["candidate_preview_membership_comparison"] = comparison
        validation["validation_sha256_before_self_reference"] = sha256(
            json.dumps(validation, ensure_ascii=False, sort_keys=True).encode())
        validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        review_path = research / "source_review.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        review.update(
            status="historical_membership_verified_market_and_execution_pending",
            baseline_verified=True,
            regular_and_temporary_changes_verified=True,
            historical_pool_accepted=True,
            backtest_performed=False,
            membership_validation=str(validation_path.relative_to(root)),
            baseline_source_tier="independent_contemporaneous_secondary_archive",
            required_before_acceptance=[
                "600745 and remaining market/image/prediction coverage treatment",
                "historical ST survivorship and trading-status validation",
                "share adjustments, cash dividends and total-return treatment",
                "board-specific historical execution rules and formal report rerun",
            ],
        )
        review_path.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        preparation_path = research / "preparation_status.json"
        preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
        preparation.update(
            status="historical_membership_verified_market_coverage_pending",
            research_interval_finalized=True,
            historical_pool_accepted=True,
            membership_validation=str(validation_path.relative_to(root)),
            backtest_performed=False,
        )
        preparation_path.write_text(json.dumps(preparation, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
        print(f"verified snapshots: {len(snapshot_audit)}")
        print(f"intervals: {len(records)}; weekly rows: {coverage['stock_week_rows']}")
        print(f"candidate/formal exact match: {comparison['exact_match']}")
        return 0
    except (OSError, ValueError, KeyError, requests.RequestException) as exc:
        print(f"Stage17 membership verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
