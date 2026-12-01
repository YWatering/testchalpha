"""Verify the Stage 17 CSI300 membership chain against archived snapshots."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, time
from io import BytesIO, StringIO
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests

from .stage17_membership import HistoricalUniverse, MemberInterval, SHANGHAI, load_universe

YFIUA_REPOSITORY = "yfiua/index-constituents"
SHANSB_REPOSITORY = "shansb/cn-market-data-archive"

ARCHIVE_SPECS = (
    {"source": "yfiua", "repository": YFIUA_REPOSITORY,
     "path": "docs/2024/01/constituents-csi300.csv", "kind": "csv",
     "source_path": "get-constituents.py"},
    {"source": "yfiua", "repository": YFIUA_REPOSITORY,
     "path": "docs/2025/04/constituents-csi300.csv", "kind": "csv",
     "source_path": "get-constituents.py"},
    {"source": "yfiua", "repository": YFIUA_REPOSITORY,
     "path": "docs/2025/07/constituents-csi300.csv", "kind": "csv",
     "source_path": "get-constituents.py"},
    {"source": "yfiua", "repository": YFIUA_REPOSITORY,
     "path": "docs/2025/10/constituents-csi300.csv", "kind": "csv",
     "source_path": "get-constituents.py"},
    {"source": "yfiua", "repository": YFIUA_REPOSITORY,
     "path": "docs/2026/01/constituents-csi300.csv", "kind": "csv",
     "source_path": "get-constituents.py"},
    {"source": "shansb", "repository": SHANSB_REPOSITORY,
     "path": "00300-沪深300/archive/20260506.xlsx", "kind": "xlsx",
     "source_path": "scripts/update_hs300_cons.py"},
    {"source": "shansb", "repository": SHANSB_REPOSITORY,
     "path": "00300-沪深300/archive/20260616.xlsx", "kind": "xlsx",
     "source_path": "scripts/update_hs300_cons.py"},
    {"source": "shansb", "repository": SHANSB_REPOSITORY,
     "path": "00300-沪深300/archive/20261020.xlsx", "kind": "xlsx",
     "source_path": "scripts/update_hs300_cons.py"},
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def symbol_exchange(symbol: str) -> str:
    if len(symbol) != 6 or not symbol.isascii() or not symbol.isdigit():
        raise ValueError(f"invalid A-share symbol: {symbol}")
    if symbol.startswith(("5", "6", "9")):
        return "SSE"
    if symbol.startswith(("0", "1", "2", "3")):
        return "SZSE"
    raise ValueError(f"unsupported CSI300 exchange prefix: {symbol}")


def parse_yfiua_csv(content: bytes) -> dict[str, str]:
    text = content.decode("utf-8-sig")
    rows = list(csv.DictReader(StringIO(text)))
    if set(rows[0] if rows else {}) != {"Symbol", "Name"}:
        raise ValueError("unexpected yfiua CSI300 snapshot columns")
    members = {}
    for row in rows:
        raw = row["Symbol"].strip()
        if not (raw.endswith(".SS") or raw.endswith(".SZ")):
            raise ValueError(f"unexpected archived symbol suffix: {raw}")
        symbol = raw[:6]
        if symbol in members or symbol_exchange(symbol) not in {"SSE", "SZSE"}:
            raise ValueError("duplicate or invalid archived member")
        members[symbol] = row["Name"].strip()
    if len(members) != 300:
        raise ValueError(f"archived CSI300 snapshot has {len(members)} members")
    return members


def parse_official_xlsx(content: bytes) -> tuple[date, dict[str, str]]:
    import pandas as pd

    frame = pd.read_excel(BytesIO(content), dtype=str)
    if len(frame) != 300 or len(frame.columns) != 9:
        raise ValueError("unexpected official CSI300 snapshot shape")
    dates = {datetime.strptime(value, "%Y%m%d").date() for value in frame.iloc[:, 0]}
    if len(dates) != 1 or set(frame.iloc[:, 1]) != {"000300"}:
        raise ValueError("official CSI300 snapshot date or index code is invalid")
    members = {}
    for symbol, name in zip(frame.iloc[:, 4], frame.iloc[:, 5]):
        symbol = str(symbol).zfill(6)
        if symbol in members:
            raise ValueError("duplicate official snapshot member")
        symbol_exchange(symbol)
        members[symbol] = str(name).strip()
    if len(members) != 300:
        raise ValueError("official snapshot does not contain 300 unique members")
    return dates.pop(), members


def replay_state(baseline: dict[str, str], ledger: dict, *, baseline_date: date,
                 as_of: date) -> dict[str, str]:
    if as_of < baseline_date:
        raise ValueError("snapshot predates the verified baseline")
    state = dict(baseline)
    events = sorted((row for row in ledger["events"] if row.get("effective_from")),
                    key=lambda row: (row["effective_from"], row["id"]))
    for event in events:
        effective = date.fromisoformat(event["effective_from"])
        if not baseline_date < effective <= as_of:
            continue
        for pair in event["pairs"]:
            outgoing, incoming = pair["out_symbol"], pair["in_symbol"]
            if outgoing not in state or incoming in state:
                raise ValueError(f"membership replay mismatch at event {event['id']}")
            state.pop(outgoing)
            state[incoming] = pair["in_name"]
    if len(state) != 300:
        raise ValueError("membership replay changed the CSI300 member count")
    return state


def build_intervals(baseline: dict[str, str], ledger: dict, *, baseline_session: date,
                    baseline_announced_at: datetime, coverage_end: date,
                    baseline_source: str) -> tuple[MemberInterval, ...]:
    if baseline_announced_at >= datetime.combine(baseline_session, time(), tzinfo=SHANGHAI):
        raise ValueError("baseline evidence must precede the baseline session")
    records = [MemberInterval(
        symbol=symbol, name=name, exchange=symbol_exchange(symbol),
        effective_from=baseline_session, effective_to=None,
        announced_at=baseline_announced_at, removal_announced_at=None,
        source=baseline_source,
    ) for symbol, name in sorted(baseline.items())]
    active = {row.symbol: position for position, row in enumerate(records)}
    events = sorted((row for row in ledger["events"] if row.get("effective_from")),
                    key=lambda row: (row["effective_from"], row["id"]))
    for event in events:
        effective = date.fromisoformat(event["effective_from"])
        if not baseline_session < effective <= coverage_end:
            continue
        announced = datetime.fromisoformat(event["announced_at_conservative"])
        for pair in event["pairs"]:
            outgoing, incoming = pair["out_symbol"], pair["in_symbol"]
            if outgoing not in active or incoming in active:
                raise ValueError(f"interval replay mismatch at event {event['id']}")
            position = active.pop(outgoing)
            records[position] = replace(records[position], effective_to=effective,
                                        removal_announced_at=announced)
            records.append(MemberInterval(
                symbol=incoming, name=pair["in_name"], exchange=symbol_exchange(incoming),
                effective_from=effective, effective_to=None, announced_at=announced,
                removal_announced_at=None, source=f"csindex-announcement:{event['id']}",
            ))
            active[incoming] = len(records) - 1
    return tuple(sorted(records, key=lambda row: (row.symbol, row.effective_from)))


class ArchiveCollector:
    def __init__(self, root: Path, *, session: requests.Session | None = None):
        self.root = root.resolve()
        self.directory = self.root / "data/raw/stage17/membership_archive"
        self.session = session or requests.Session()

    def _cached(self, name: str, url: str) -> tuple[bytes, dict]:
        path = self.directory / name
        proof_path = path.with_suffix(path.suffix + ".source.json")
        if path.exists() and proof_path.exists():
            content = path.read_bytes()
            proof = json.loads(proof_path.read_text(encoding="utf-8"))
            if proof.get("url") != url or proof.get("sha256") != sha256(content):
                raise ValueError(f"archived evidence integrity mismatch: {path}")
            return content, proof
        response = self.session.get(url, timeout=(5, 30))
        response.raise_for_status()
        content = response.content
        if not content:
            raise ValueError(f"empty archived evidence: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        proof = {"url": url, "sha256": sha256(content), "bytes": len(content),
                 "local_file": str(path.relative_to(self.root))}
        proof_path.write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
        return content, proof

    def collect(self, spec: dict) -> dict:
        repository, path = spec["repository"], spec["path"]
        api = f"https://api.github.com/repos/{repository}/commits?path={quote(path)}&per_page=5"
        path_key = sha256(path.encode())[:12]
        metadata, metadata_proof = self._cached(
            f"{spec['source']}-{path_key}-{Path(path).name}.commits.json", api)
        commits = json.loads(metadata)
        if not isinstance(commits, list) or not commits:
            raise ValueError(f"snapshot path has no immutable commit: {path}")
        commit = commits[0]
        commit_sha = commit["sha"]
        committed_at = datetime.fromisoformat(
            commit["commit"]["committer"]["date"].replace("Z", "+00:00"))
        raw_url = f"https://raw.githubusercontent.com/{repository}/{commit_sha}/{quote(path)}"
        suffix = ".csv" if spec["kind"] == "csv" else ".xlsx"
        content, content_proof = self._cached(
            f"{spec['source']}-{commit_sha[:12]}-{Path(path).stem}{suffix}", raw_url)
        if spec["kind"] == "csv":
            members = parse_yfiua_csv(content)
            snapshot_date = committed_at.astimezone(SHANGHAI).date()
            year, month = (int(value) for value in Path(path).parts[-3:-1])
            if (snapshot_date.year, snapshot_date.month) != (year, month):
                raise ValueError("monthly snapshot commit is outside its archive month")
        else:
            snapshot_date, members = parse_official_xlsx(content)
            lag = committed_at.astimezone(SHANGHAI).date().toordinal() - snapshot_date.toordinal()
            if not 0 <= lag <= 7:
                raise ValueError("official snapshot archive commit lag is implausible")
        source_path = spec["source_path"]
        source_url = (f"https://raw.githubusercontent.com/{repository}/{commit_sha}/"
                      f"{quote(source_path)}")
        source_code, source_proof = self._cached(
            f"{spec['source']}-{commit_sha[:12]}-{Path(source_path).name}", source_url)
        normalized = source_code.decode("utf-8", errors="replace")
        if "oss-ch.csindex.com.cn" in normalized and "000300cons.xls" in normalized:
            collector_upstream = "csindex_official_000300cons"
            upstream_is_official = True
        elif spec["source"] == "yfiua" and "wglh.com/ChinaIndicesCon/SH000300/" in normalized:
            collector_upstream = "wglh_secondary_csi300"
            upstream_is_official = False
        else:
            raise ValueError("archive collector source does not identify the official CSI300 file")
        return {
            "source": spec["source"], "repository": repository, "path": path,
            "snapshot_date": str(snapshot_date), "commit_sha": commit_sha,
            "committed_at": committed_at.isoformat(), "members": members,
            "path_commit_count": len(commits),
            "metadata_evidence": metadata_proof, "content_evidence": content_proof,
            "collector_source_evidence": source_proof,
            "collector_upstream": collector_upstream,
            "upstream_is_official": upstream_is_official,
        }


def verify_snapshots(baseline: dict[str, str], ledger: dict, snapshots: list[dict],
                     *, baseline_date: date) -> list[dict]:
    results = []
    for snapshot in snapshots:
        as_of = date.fromisoformat(snapshot["snapshot_date"])
        expected = replay_state(baseline, ledger, baseline_date=baseline_date, as_of=as_of)
        observed = snapshot["members"]
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        if missing or extra:
            raise ValueError(
                f"independent snapshot mismatch on {as_of}: missing={missing[:5]}, extra={extra[:5]}"
            )
        results.append({key: value for key, value in snapshot.items() if key != "members"} | {
            "member_count": len(observed), "exact_symbol_match": True,
            "expected_symbols_sha256": sha256("\n".join(sorted(expected)).encode()),
            "observed_symbols_sha256": sha256("\n".join(sorted(observed)).encode()),
        })
    return results


def write_intervals(path: Path, records: tuple[MemberInterval, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["index_code", "symbol", "name", "exchange", "effective_from", "effective_to",
              "announced_at", "removal_announced_at", "source"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({"index_code": "000300", "symbol": row.symbol, "name": row.name,
                             "exchange": row.exchange, "effective_from": row.effective_from,
                             "effective_to": row.effective_to or "", "announced_at": row.announced_at.isoformat(),
                             "removal_announced_at": row.removal_announced_at.isoformat()
                             if row.removal_announced_at else "", "source": row.source})


def materialize_weekly_pool(universe: HistoricalUniverse, calendar_path: Path,
                            output_path: Path) -> dict:
    with calendar_path.open(encoding="utf-8-sig", newline="") as handle:
        calendar = list(csv.DictReader(handle))
    rows, coverage = [], []
    for week in calendar:
        signal = date.fromisoformat(week["signal_date"])
        entry = date.fromisoformat(week["entry_date"]) if week["entry_date"] else None
        members = universe.members_on(signal)
        eligible = 0
        for member in members:
            permitted = member.eligible_for_entry(signal, entry) if entry else None
            eligible += permitted is True
            rows.append({"signal_date": str(signal), "entry_date": str(entry or ""),
                         "symbol": member.symbol, "name": member.name, "exchange": member.exchange,
                         "eligible_for_entry": permitted, "effective_from": member.effective_from,
                         "effective_to": member.effective_to or "", "source": member.source})
        coverage.append({"signal_date": str(signal), "official_member_count": len(members),
                         "eligible_for_entry": eligible if entry else None})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"weeks": len(coverage), "stock_week_rows": len(rows), "coverage": coverage,
            "weekly_pool_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest()}


def compare_candidate_pool(candidate_path: Path, formal_path: Path) -> dict:
    def read(path: Path) -> dict[tuple[str, str], tuple[bool | None, bool]]:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = {}
        for row in rows:
            value = row["eligible_for_entry"]
            permitted = None if value in {"", "None"} else value == "True"
            has_entry = bool(row.get("entry_date", "fixture-entry"))
            key = row["signal_date"], row["symbol"]
            if key in result:
                raise ValueError(f"duplicate weekly membership row: {key}")
            result[key] = permitted, has_entry
        return result

    candidate, formal = read(candidate_path), read(formal_path)
    missing = sorted(set(formal) - set(candidate))
    extra = sorted(set(candidate) - set(formal))
    common = set(candidate) & set(formal)
    entry = sorted(key for key in common if candidate[key][1] != formal[key][1])
    eligibility = sorted(key for key in common
                         if candidate[key][1] and formal[key][1]
                         and candidate[key][0] != formal[key][0])
    pending = sum(not formal[key][1] for key in common)
    return {"candidate_rows": len(candidate), "formal_rows": len(formal),
            "missing_candidate_keys": len(missing), "extra_candidate_keys": len(extra),
            "entry_date_presence_mismatches": len(entry),
            "eligibility_mismatches": len(eligibility), "terminal_pending_rows": pending,
            "exact_match": not (missing or extra or entry or eligibility),
            "examples": {"missing": missing[:10], "extra": extra[:10],
                         "entry": entry[:10], "eligibility": eligibility[:10]}}


def load_verified_universe(intervals: Path, provenance: Path) -> HistoricalUniverse:
    return load_universe(intervals, provenance)
