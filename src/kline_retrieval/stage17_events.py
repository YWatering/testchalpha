"""Parse auditable CSI300 changes; keep reconstructed pools behind the source gate."""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path

from .stage17_membership import signal_cutoff
from .stage17_sources import describe_detail


def _code(value: object) -> str | None:
    text = str(value).strip()
    return text if re.fullmatch(r"[0-9]{6}", text) else None


def validate_pairs(pairs: list[dict], expected: int | None = None) -> list[dict]:
    if not pairs or (expected is not None and len(pairs) != expected):
        raise ValueError(f"CSI300 change count mismatch: {len(pairs)}, expected {expected}")
    outgoing = [row["out_symbol"] for row in pairs]
    incoming = [row["in_symbol"] for row in pairs]
    if (any(not _code(symbol) for symbol in outgoing + incoming)
            or len(set(outgoing)) != len(outgoing) or len(set(incoming)) != len(incoming)
            or set(outgoing) & set(incoming)):
        raise ValueError("duplicate, overlapping or invalid CSI300 changes")
    return pairs


def parse_pdf_text(text: str, expected: int) -> list[dict]:
    heading = re.search(r"沪深\s*300\s*指数样本调整名单[：:]", text)
    if not heading:
        raise ValueError("missing CSI300 adjustment heading")
    remaining = text[heading.end():]
    boundary = re.search(r"[^\n]*指数(?:样本调整|备选)名单[：:]", remaining)
    section = remaining[:boundary.start()] if boundary else remaining
    if not re.search(r"调出名单\s+调入名单", section):
        raise ValueError("unrecognized CSI300 outgoing/incoming column order")
    pairs = []
    for line in section.splitlines():
        if not re.search(r"(?<!\d)[0-9]{6}(?!\d)", line):
            continue
        match = re.fullmatch(r"\s*([0-9]{6})\s+(.+?)\s+([0-9]{6})\s+(.+?)\s*", line)
        if not match:
            raise ValueError(f"unparsed CSI300 adjustment row: {line}")
        out_code, out_name, in_code, in_name = match.groups()
        pairs.append(dict(out_symbol=out_code, out_name=out_name,
                          in_symbol=in_code, in_name=in_name))
    return validate_pairs(pairs, expected)


def parse_excel_rows(rows: list[list[object]]) -> list[dict]:
    if len(rows) < 3:
        raise ValueError("empty adjustment workbook")
    header = [str(value).strip() for value in rows[0]]
    if header[:2] != ["指数代码", "指数简称"]:
        raise ValueError("unrecognized adjustment workbook header")
    try:
        out_start, in_start = header.index("调出"), header.index("调入")
    except ValueError as exc:
        raise ValueError("missing adjustment workbook column groups") from exc
    width = len(header)
    if out_start != 2 or in_start <= out_start or (in_start - out_start) % 2 or (width - in_start) % 2:
        raise ValueError("invalid adjustment workbook column groups")
    columns = [str(value).strip() for value in rows[1]]
    for start, stop in ((out_start, in_start), (in_start, width)):
        for position in range(start, stop, 2):
            if columns[position] != "证券代码" or columns[position + 1] not in {"证券简称", "证券名称"}:
                raise ValueError("unrecognized adjustment workbook security columns")
    outgoing, incoming = [], []
    for row in rows[2:]:
        if str(row[0]).strip() != "000300":
            continue
        if len(row) != width or re.sub(r"\s+", "", str(row[1])) != "沪深300":
            raise ValueError("invalid CSI300 adjustment workbook row")
        for start, stop, destination in ((out_start, in_start, outgoing), (in_start, width, incoming)):
            for position in range(start, stop, 2):
                value = str(row[position]).strip()
                if value in {"-", "", "nan", "None"}:
                    continue
                if not _code(value):
                    raise ValueError("invalid security code in adjustment workbook")
                destination.append((value, str(row[position + 1]).strip()))
    if len(outgoing) != len(incoming):
        raise ValueError("unequal outgoing/incoming adjustments")
    return validate_pairs([dict(out_symbol=a, out_name=b, in_symbol=c, in_name=d)
                           for (a, b), (c, d) in zip(outgoing, incoming)])


def read_evidence(root: Path, evidence: dict) -> Path:
    path = (root / evidence["local_file"]).resolve()
    if not path.is_relative_to((root / "data/raw/stage17").resolve()):
        raise ValueError("evidence path is outside Stage17 raw directory")
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
        raise ValueError(f"evidence hash mismatch: {path}")
    return path


def effective_session(record: dict, pairs: list[dict], sessions: list[date],
                      delistings: dict[str, date]) -> date | None:
    if record["contingent_effective_date"]:
        dates = {delistings.get(pair["out_symbol"]) for pair in pairs}
        if None in dates or len(dates) != 1:
            raise ValueError("contingent adjustment lacks a unique official delisting date")
        result = dates.pop()
        if result not in sessions:
            raise ValueError("official delisting date not in available trading calendar")
    elif record["effective_after_close"]:
        close = date.fromisoformat(record["effective_after_close"])
        position = bisect.bisect_right(sessions, close)
        if position == len(sessions):
            return None  # A future announcement is retained but never applied to this snapshot.
        if close not in sessions:
            raise ValueError("announced close date not in available trading calendar")
        result = sessions[position]
    else:
        raise ValueError("unrecognized effective-date rule")
    if date.fromisoformat(record["publish_date"]) >= result:
        raise ValueError("adjustment publication must precede its effective session")
    return result


def rollback(anchor: dict[str, str], events: list[dict], *, start: date,
             anchor_date: date, expected: int = 300) -> tuple[dict[str, str], list[dict]]:
    state = dict(anchor)
    if len(state) != expected:
        raise ValueError("invalid anchor member count")
    trace = []
    applicable = [event for event in events if event["effective_from"] is not None
                  and start < date.fromisoformat(event["effective_from"]) <= anchor_date]
    keys = [(event["effective_from"], event["id"]) for event in applicable]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate adjustment event")
    for event in sorted(applicable, key=lambda item: (item["effective_from"], item["id"]), reverse=True):
        pairs = validate_pairs(event["pairs"])
        incoming = {item["in_symbol"] for item in pairs}
        outgoing = {item["out_symbol"] for item in pairs}
        if not incoming <= state.keys() or outgoing & state.keys():
            raise ValueError(f"rollback membership mismatch at announcement {event['id']}")
        state = {symbol: name for symbol, name in state.items() if symbol not in incoming}
        state.update({item["out_symbol"]: item["out_name"] for item in pairs})
        if len(state) != expected:
            raise ValueError("rollback changed total constituent count")
        trace.append({"id": event["id"], "effective_from": event["effective_from"],
                      "reversed_pairs": len(pairs), "members_before_event": len(state)})
    return state, trace


def audit_candidate_pool(root: Path, ledger: dict) -> dict:
    """Reverse events and inspect data coverage, without bypassing load_universe's gate."""
    import pandas as pd

    probe = json.loads((root / "research/stage17/membership_source_probe.json").read_text())
    proof = next(item for item in probe["sources"] if item["source"] == "csindex_official_snapshot")
    snapshot = pd.read_excel(read_evidence(root, proof), dtype=str)
    if len(snapshot) != 300 or set(snapshot.iloc[:, 1]) != {"000300"}:
        raise ValueError("unexpected CSI300 anchor shape")
    anchor_dates = {datetime.strptime(value, "%Y%m%d").date() for value in snapshot.iloc[:, 0]}
    if len(anchor_dates) != 1:
        raise ValueError("anchor contains multiple dates")
    anchor_date = anchor_dates.pop()
    if any(event["effective_from"] is None and event["effective_after_close"]
           and date.fromisoformat(event["effective_after_close"]) < anchor_date
           for event in ledger["events"]):
        raise ValueError("trading calendar gap before anchor prevents safe event replay")
    anchor = dict(zip(snapshot.iloc[:, 4], snapshot.iloc[:, 5]))
    if any(not _code(value) for value in anchor):
        raise ValueError("invalid anchor security code")
    with (root / "research/stage17/market_calendar.csv").open(encoding="utf-8-sig", newline="") as handle:
        calendar = list(csv.DictReader(handle))
    start = date.fromisoformat(calendar[0]["signal_date"])
    if anchor_date < date.fromisoformat(calendar[-1]["signal_date"]):
        raise ValueError("anchor predates candidate calendar")
    state, trace = rollback(anchor, ledger["events"], start=start, anchor_date=anchor_date)
    baseline = dict(state)
    events = sorted((event for event in ledger["events"] if event["effective_from"]
                     and start < date.fromisoformat(event["effective_from"]) <= anchor_date),
                    key=lambda row: (row["effective_from"], row["id"]))
    symbols = sorted(set(state) | {pair["in_symbol"] for event in events for pair in event["pairs"]})
    contract = json.loads((root / "research/stage17/input_contract.json").read_text())
    histories = {}
    with sqlite3.connect((root / contract["database"]).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM dataset_meta"))
        if (metadata.get("source_hash") != contract["raw_source_hash"]
                or metadata.get("reconstructed_source_hash") != contract["reconstructed_source_hash"]
                or metadata.get("price_basis") != contract["price_basis"]):
            raise ValueError("candidate coverage database does not match pinned Stage16 inputs")
        for symbol in symbols:
            # Keep compact date lists only, not full-market OHLC arrays or vector indexes.
            rows = connection.execute(
                "SELECT date, reconstructed_open > 0 AND reconstructed_high > 0 "
                "AND reconstructed_low > 0 AND reconstructed_close > 0 "
                "FROM daily_bars WHERE symbol=? ORDER BY date", (symbol,)).fetchall()
            histories[symbol] = ([row[0] for row in rows], [row[0] for row in rows if row[1]])
    output = root / "data/processed/stage17/candidate_weekly_pool.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    weeks, exceptions = [], []
    event_position = 0
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["signal_date", "entry_date", "symbol", "name", "eligible_for_entry",
                  "raw_signal_bar_present", "reconstructed_signal_bar_present",
                  "valid_reconstructed_history_count", "history_400_available", "membership_status"]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for week in calendar:
            signal = date.fromisoformat(week["signal_date"])
            while event_position < len(events) and events[event_position]["effective_from"] <= str(signal):
                event = events[event_position]
                outgoing = {pair["out_symbol"] for pair in event["pairs"]}
                incoming = {pair["in_symbol"] for pair in event["pairs"]}
                if not outgoing <= state.keys() or incoming & state.keys():
                    raise ValueError("forward membership replay mismatch")
                for pair in event["pairs"]:
                    state.pop(pair["out_symbol"])
                    state[pair["in_symbol"]] = pair["in_name"]
                event_position += 1
            if len(state) != 300:
                raise ValueError("candidate week does not contain 300 members")
            entry = week["entry_date"]
            known_removals = {pair["out_symbol"] for event in events
                              if str(signal) < event["effective_from"] <= entry
                              and datetime.fromisoformat(event["announced_at_conservative"]) <= signal_cutoff(signal)
                              for pair in event["pairs"]} if entry else set()
            summary = {"signal_date": str(signal), "members": len(state),
                       "known_removed_before_entry": len(known_removals), "missing_raw_signal": 0,
                       "missing_reconstructed_signal": 0, "insufficient_400_history": 0}
            for symbol, name in sorted(state.items()):
                raw, reconstructed = histories[symbol]
                raw_pos = bisect.bisect_left(raw, str(signal))
                rec_pos = bisect.bisect_left(reconstructed, str(signal))
                raw_present = raw_pos < len(raw) and raw[raw_pos] == str(signal)
                rec_present = rec_pos < len(reconstructed) and reconstructed[rec_pos] == str(signal)
                count = bisect.bisect_right(reconstructed, str(signal))
                enough = rec_present and count >= 400
                summary["missing_raw_signal"] += not raw_present
                summary["missing_reconstructed_signal"] += not rec_present
                summary["insufficient_400_history"] += not enough
                row = dict(signal_date=str(signal), entry_date=entry, symbol=symbol, name=name,
                           eligible_for_entry=bool(entry) and symbol not in known_removals,
                           raw_signal_bar_present=raw_present, reconstructed_signal_bar_present=rec_present,
                           valid_reconstructed_history_count=count, history_400_available=enough,
                           membership_status="reverse_derived_candidate_not_accepted")
                writer.writerow(row)
                if not raw_present or not enough:
                    exceptions.append(row)
            weeks.append(summary)
    # The state after all remaining historical events must reproduce the original dated anchor.
    for event in events[event_position:]:
        for pair in event["pairs"]:
            if pair["out_symbol"] not in state or pair["in_symbol"] in state:
                raise ValueError("terminal anchor replay mismatch")
            state.pop(pair["out_symbol"])
            state[pair["in_symbol"]] = pair["in_name"]
    if set(state) != set(anchor):
        raise ValueError("forward replay does not reproduce the official anchor")
    exceptions_path = output.with_name("candidate_coverage_exceptions.csv")
    with exceptions_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(exceptions)
    return {"format": "stage17-candidate-membership-audit-v1",
            "status": "reverse_replay_consistent_independent_baseline_pending",
            "historical_pool_accepted": False, "backtest_performed": False,
            "database": contract["database"], "raw_source_hash": contract["raw_source_hash"],
            "reconstructed_source_hash": contract["reconstructed_source_hash"],
            "anchor_date": str(anchor_date), "anchor_evidence": proof,
            "baseline_signal_date": str(start), "baseline_members": len(baseline),
            "baseline_symbols": sorted(baseline), "unique_historical_symbols": len(symbols),
            "applied_adjustment_events": len(events), "rollback_trace": trace,
            "forward_replay_matches_anchor": True,
            "weekly_pool_file": str(output.relative_to(root)),
            "weekly_pool_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "coverage_exceptions_file": str(exceptions_path.relative_to(root)),
            "weeks": weeks, "stock_week_rows": sum(row["members"] for row in weeks),
            "missing_raw_signal_stock_weeks": sum(row["missing_raw_signal"] for row in weeks),
            "insufficient_400_history_stock_weeks": sum(row["insufficient_400_history"] for row in weeks),
            "entirely_missing_symbols": [symbol for symbol in symbols if not histories[symbol][0]],
            "limitations": ["Candidate output cannot pass the verified historical universe loader.",
                            "An independent starting-date anchor and complete change review remain required.",
                            "400 valid observations are a preliminary coverage count, not full image/index validation.",
                            "Names may reflect later official names and are display-only, not model inputs.",
                            "No members are dropped for suspension, missing bars or insufficient history."]}


def collect_events(root: Path) -> dict:
    import pandas as pd
    import pdfplumber

    official = json.loads((root / "research/stage17/official_membership_evidence.json").read_text())
    broad = json.loads((root / "research/stage17/official_all_topics_evidence.json").read_text())
    if official["failures"] or broad["failures"]:
        raise ValueError("official evidence collection has unresolved failures")
    for report in (official, broad):
        for evidence in report["catalog_evidence"]:
            read_evidence(root, evidence)
    delisting = broad["delistings"]
    source = json.loads(read_evidence(root, delisting["evidence"]).read_text())
    delistings = {row["COMPANY_CODE"]: datetime.strptime(row["DELIST_DATE"], "%Y%m%d").date()
                 for row in source["result"] if row.get("DELIST_DATE")}
    contract = json.loads((root / "research/stage17/input_contract.json").read_text())
    with sqlite3.connect((root / contract["database"]).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        sessions = [date.fromisoformat(row[0]) for row in connection.execute(
            "SELECT DISTINCT date FROM daily_bars ORDER BY date")]
    events = []
    for record in official["details"]:
        raw_detail = json.loads(read_evidence(root, record["evidence"]).read_text())["data"]
        if raw_detail["id"] != record["id"] or any(
                record[key] != value for key, value in describe_detail(raw_detail).items()):
            raise ValueError("official detail summary does not match original evidence")
        pairs = []
        match = re.search(r"沪深300指数更换([0-9]+)只样本", re.sub(r"\s+", "", record["text"]))
        expected = int(match[1]) if match else None
        for evidence in record["attachments"]:
            path = read_evidence(root, evidence)
            if path.suffix == ".pdf":
                if expected is None:
                    raise ValueError("regular adjustment lacks stated CSI300 count")
                with pdfplumber.open(path) as document:
                    text = "\n".join(page.extract_text() or "" for page in document.pages)
                pairs.extend(parse_pdf_text(text, expected))
            else:
                sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
                if len(sheets) != 1:
                    raise ValueError("unexpected number of adjustment workbook sheets")
                pairs.extend(parse_excel_rows(next(iter(sheets.values())).fillna("").values.tolist()))
        validate_pairs(pairs, expected)
        effective = effective_session(record, pairs, sessions, delistings)
        events.append({"id": record["id"], "publish_date": record["publish_date"],
                       "announced_at_conservative": record["publish_date"] + "T23:59:59+08:00",
                       "publication_time_precision": "date_only_end_of_day_assumption",
                       "effective_after_close": record["effective_after_close"],
                       "effective_from": str(effective) if effective else None,
                       "status": "effective_date_resolved" if effective else "future_not_applied",
                       "date_rule": "official_delisting_date" if record["contingent_effective_date"]
                       else "next_trading_session_after_stated_close",
                       "pairs": pairs, "evidence": [record["evidence"], *record["attachments"]]})
    main_ids = {row["id"] for row in official["details"]}
    extra = [{"id": row["id"], "title": row["title"], "publish_date": row["publish_date"]}
             for row in broad["details"] if row["id"] not in main_ids]
    if not main_ids <= {row["id"] for row in broad["details"]}:
        raise ValueError("broad official catalog does not contain every rebalance announcement")
    return {"format": "stage17-official-change-ledger-v1", "events": events,
            "all_topics_additional_candidates": extra,
            "historical_pool_accepted": False, "backtest_performed": False,
            "limitations": ["Full-catalog additional candidates require explicit classification.",
                            "A reverse-derived baseline is not an independently verified historical anchor.",
                            "Date-only announcements conservatively become available at end of day."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        result = collect_events(root)
        output = root / "research/stage17/official_change_ledger.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        candidate = audit_candidate_pool(root, result)
        (output.parent / "candidate_membership_audit.json").write_text(
            json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"events: {len(result['events'])}; additional candidates: {len(result['all_topics_additional_candidates'])}")
        print(f"candidate stock-weeks: {candidate['stock_week_rows']}; missing bars: {candidate['missing_raw_signal_stock_weeks']}")
        print(output)
        return 0
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"Stage17 event preparation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
