"""Audit Stage17 saved-model provenance or full candidate query coverage, read-only."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from kline_retrieval.stage17_audit import (
    audit_saved_training, coverage_rows, file_hash, read_candidate_pool,
    requested_index_keys, summarize_coverage,
)
from kline_retrieval.stage17_inputs import verify_inputs
from kline_retrieval.stage17_prediction import readonly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("model", "coverage"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "research/stage17/input_contract.json").read_text(encoding="utf-8"))
    verify_inputs(contract, root)
    base = {"format": f"stage17-{args.kind}-audit-v1", "formal_backtest_performed": False,
            "raw_source_hash": contract["raw_source_hash"],
            "reconstructed_source_hash": contract["reconstructed_source_hash"]}
    if args.kind == "model":
        import torch
        directory = root / "data/processed/cnn_stage11"
        paths = {name: directory / f"{name}.json" for name in ("splits", "training", "evaluation")}
        records = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
        checkpoint = directory / "cnn_stage11.pt"
        # Only load the project's local checkpoint, never an untrusted downloaded pickle.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        result = {**base, **audit_saved_training(records["splits"], records["training"], payload, records["evaluation"])}
        result["checkpoint_sha256"] = file_hash(checkpoint)
        result["artifact_sha256"] = {name: file_hash(path) for name, path in paths.items()}
        result["current_training_code_sha256"] = file_hash(root / "src/kline_retrieval/cnn.py")
        manifest_path = root / contract["index_manifests"]["cnn"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if result["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("audited checkpoint is not the current CNN index checkpoint")
        for relative in manifest["indexes"]:
            with readonly(manifest_path.parent / relative) as connection:
                stored = json.loads(connection.execute("SELECT config_json FROM feature_versions").fetchone()[0])
            if (stored.get("checkpoint_sha256") != result["checkpoint_sha256"]
                    or stored.get("model_version") != result["model_version"]):
                raise ValueError("CNN shard checkpoint/model provenance mismatch")
        result["verified_cnn_shard_checkpoint_count"] = len(manifest["indexes"])
        result["latest_index_checkpoint_matches"] = True
        result["latest_source_equals_training_source"] = result["training_source_hash"] == contract["reconstructed_source_hash"]
        output = root / "research/stage17/model_time_audit.json"
    else:
        pool, audit = read_candidate_pool(root, contract)
        print(f"Checking exact keys for {len(pool)} candidate stock-weeks...", flush=True)
        index_keys = requested_index_keys(root, contract, {(row["symbol"], row["signal_date"]) for row in pool})
        rows = []
        for row in coverage_rows(root / contract["database"], pool, index_keys):
            rows.append(row)
            if len(rows) % 3000 == 0:
                print(f"Rendered/checked {len(rows)}/{len(pool)} stock-weeks", flush=True)
        by_week = defaultdict(list)
        for row in rows:
            by_week[row["signal_date"]].append(row)
        detail = root / "data/processed/stage17/query_coverage.csv"
        with detail.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = {**base, "status": "full_candidate_query_render_and_key_audit_not_full_prediction",
                  "historical_pool_accepted": False, "membership_sha256": audit["weekly_pool_sha256"],
                  "summary": summarize_coverage(rows),
                  "weeks": [{"signal_date": day, **summarize_coverage(items)} for day, items in sorted(by_week.items())],
                  "detail_file": str(detail.relative_to(root)), "detail_sha256": file_hash(detail),
                  "limitations": ["All three charts rendered per available query; no model inference or full retrieval performed.",
                      "Exact key presence is not vector-content integrity verification.",
                      "Absent query index keys do not block on-the-fly query embedding.",
                      "Index builders currently require future-20 observations for historical candidate inclusion.",
                      "Query future actual-label availability does not filter query eligibility.",
                      "Candidate membership and source semantics remain unaccepted."]}
        output = root / "research/stage17/query_coverage_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audit written: {output}", flush=True)
    print(json.dumps(result.get("summary", {"status": result["status"]}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
