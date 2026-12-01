"""Run a bounded preview batch through the actual latest-data website API."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def api(base: str, path: str, body: dict | None = None) -> dict:
    request = Request(base.rstrip("/") + path,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8017")
    parser.add_argument("--symbol", default="000001")
    parser.add_argument("--date", required=True)
    parser.add_argument("--models", nargs="+", choices=("colproj", "cnn"), default=["colproj"])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage17/web_preview.json"))
    parser.add_argument("--audit-output", type=Path, default=Path("research/stage17/website_integration_audit.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (root / args.output).resolve()
    if not output.is_relative_to(root / "data/processed/stage17") or output.suffix != ".json":
        parser.error("preview payload must be a JSON file under data/processed/stage17")
    audit_path = (root / args.audit_output).resolve()
    if (audit_path.parent != root / "research/stage17" or audit_path.suffix != ".json"
            or not audit_path.name.startswith("website_")):
        parser.error("audit must be a website_*.json file under research/stage17")
    contract = json.loads((root / "research/stage17/input_contract.json").read_text(encoding="utf-8"))
    health = api(args.base_url, "/api/health")
    status = api(args.base_url, "/api/stage17/status")
    if (not status.get("available") or status.get("formal_backtest_allowed") is not False
            or health["source_hash"] != contract["reconstructed_source_hash"]
            or health.get("price_basis") != "reconstructed"
            or status["raw_source_hash"] != contract["raw_source_hash"]):
        raise ValueError("website is not the pinned stage17 latest-data preview")
    if any(model not in status["models"] for model in args.models):
        parser.error("requested model is paused or not enabled in the current Stage17 website")
    results, checks = [], []
    for model in dict.fromkeys(args.models):
        query = {"mode": "stage17_weekly", "model": model, "symbol": args.symbol,
                 "date": args.date, "top_k": args.top_k, "embargo_trading_days": 3}
        print(f"Querying website: {model} {args.symbol} {args.date}", flush=True)
        result = api(args.base_url, "/api/retrieval/search", query)
        repeat = api(args.base_url, "/api/retrieval/search", query)
        research = result["research"]
        if (result.get("mode") != "stage17_weekly" or result.get("status") != "preview_ok"
                or research["source_hash"] != health["source_hash"]
                or research["membership_sha256"] != status["membership_sha256"]
                or result["model"]["index_version"] != status["models"][model]["index_version"]
                or result["model"]["checkpoint_sha256"] != status["models"][model]["checkpoint_sha256"]
                or research["formal_backtest_allowed"] is not False
                or result["matches"] != repeat["matches"]
                or result["statistics"] != repeat["statistics"]
                or repeat["performance"]["result_cache_hit"] != 1
                or any(row["label_available_date"] > args.date for row in result["matches"])):
            raise ValueError(f"{model}: version/label/cache preview audit failed")
        results.append(result)
        trace = [{key: value for key, value in row.items() if key not in {"charts", "future_chart"}}
                 for row in result["matches"]]
        checks.append({
            **query, "index_version": result["model"]["index_version"],
            "checkpoint_sha256": result["model"]["checkpoint_sha256"],
            "match_count": len(trace), "statistics": result["statistics"]["5"],
            "match_trace_sha256": hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest(),
            "all_labels_known_at_signal": True, "repeated_api_results_identical": True,
            "first_performance": result["performance"], "repeat_performance": repeat["performance"],
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "preview_only", "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit = {"format": "stage17-website-preview-audit-v1", "status": "preview_smoke_passed",
             "base_url": args.base_url, "source_hash": health["source_hash"],
             "raw_source_hash": status["raw_source_hash"], "membership_sha256": status["membership_sha256"],
             "historical_pool_accepted": False, "formal_backtest_performed": False,
             "scope": "single_symbol_api_batch_and_repeat_cache_not_full_browser_or_full_market_acceptance",
             "queries": checks, "local_payload": str(output.relative_to(root)),
             "warnings": status["warnings"]}
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Preview payload: {output}\nAudit: {audit_path}")


if __name__ == "__main__":
    main()
