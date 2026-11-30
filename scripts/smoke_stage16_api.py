"""Audit a running candidate API without publishing or exporting raw market rows."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


def audit(base_url: str, index_audit: Path) -> dict[str, object]:
    expected = json.loads(index_audit.read_text(encoding="utf-8"))
    if expected["status"] != "complete":
        raise ValueError("Full paired-index validation must complete first")

    def api(path: str, body: dict | None = None) -> dict:
        request = Request(
            base_url.rstrip("/") + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=300) as response:
            return json.load(response)

    health = api("/api/health")
    if health["source_hash"] != expected["source_hash"] or health["price_basis"] != "reconstructed":
        raise ValueError("API is not serving the audited reconstructed candidate")
    instruments = api("/api/symbols?limit=20000")["instruments"]
    if len(instruments) != expected["universe_symbols"]:
        raise ValueError("Dropdown directory count differs from audited universe")
    if any(not item["name"] or item["name"] == item["symbol"] for item in instruments):
        raise ValueError("Directory has missing display names")
    for model in ("colproj", "cnn"):
        status = health["models"][model]
        if (
            not status["available"]
            or status["sample_count"] != expected["sample_count_per_model"]
            or status["effective_indexed_symbols"] != expected["effective_symbols"]
            or sum(bool(item[f"{model}_indexed"]) for item in instruments) != expected["effective_symbols"]
        ):
            raise ValueError(f"{model}: effective coverage mismatch")
    short = [item for item in instruments if item["valid_sample_count"] == 0]
    if any(item["status"] != "insufficient_history" for item in short):
        raise ValueError("Short-history symbols are incorrectly advertised as ready")

    dates = {}
    for symbol in ("000001", "000166", "000022", "600381", "603871"):
        payload = api(f"/api/valid-dates?symbol={symbol}")
        dates[symbol] = {
            key: payload[key] for key in (
                "status", "required_history", "required_future", "latest_trading_date", "latest_valid_date"
            )
        }
        dates[symbol]["date_count"] = len(payload["dates"])
    if dates["000022"]["date_count"] or dates["000022"]["status"] != "insufficient_history":
        raise ValueError("Short-history symbol unexpectedly offers query dates")
    if dates["600381"]["latest_trading_date"] >= health["coverage"]["latest_trading_date"]:
        raise ValueError("Expected stale-symbol test case is no longer stale; select a new fixture")

    queries = []
    for model in ("colproj", "cnn"):
        query = {
            "symbol": "000166", "date": dates["000166"]["latest_valid_date"],
            "model": model, "top_k": 3, "embargo_trading_days": 3,
        }
        print(f"Querying {model}: {query['symbol']} {query['date']}", flush=True)
        first = api("/api/retrieval/search", query)
        repeat = api("/api/retrieval/search", query)
        if (
            len(first["matches"]) != 3
            or set(first["statistics"]) != {"1", "5", "10", "20"}
            or first["price_basis"] != "reconstructed"
            or first["matches"] != repeat["matches"]
            or repeat["performance"]["result_cache_hit"] != 1
        ):
            raise ValueError(f"{model}: query/cache/horizon validation failed")
        queries.append({
            **query, "match_count": len(first["matches"]),
            "first_performance": first["performance"],
            "repeat_performance": repeat["performance"],
            "cached_matches_identical": True,
        })
    return {
        "format": "stage16-expanded-api-audit-v1", "status": "passed",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": "candidate_only_not_formal_publication",
        "source_hash": health["source_hash"],
        "universe_symbols": len(instruments), "effective_symbols": expected["effective_symbols"],
        "short_history_symbols": len(short), "date_cases": dates, "queries": queries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8016")
    parser.add_argument("--index-audit", type=Path, default=Path("research/stage16/paired_index_audit.json"))
    parser.add_argument("--report", type=Path, default=Path("research/stage16/expanded_api_audit.json"))
    args = parser.parse_args()
    report = audit(args.base_url, args.index_audit)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Passed: {args.report}")


if __name__ == "__main__":
    main()
