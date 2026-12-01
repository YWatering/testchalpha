"""Point-in-time CSI300 membership, with explicit coverage and source gates."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")


def signal_cutoff(session: date) -> datetime:
    return datetime.combine(session, time(15), tzinfo=SHANGHAI)


def _timestamp(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("announcement timestamps must include a timezone")
    return timestamp


@dataclass(frozen=True)
class MemberInterval:
    symbol: str
    name: str
    exchange: str
    effective_from: date
    effective_to: date | None
    announced_at: datetime
    removal_announced_at: datetime | None
    source: str

    def __post_init__(self):
        if len(self.symbol) != 6 or not self.symbol.isascii() or not self.symbol.isdigit():
            raise ValueError("membership symbols must be six-digit identifiers")
        if self.exchange not in {"SSE", "SZSE"} or not self.source.strip():
            raise ValueError("exchange and source evidence are required")
        if self.announced_at.utcoffset() is None:
            raise ValueError("announcement timezone is required")
        if self.announced_at >= datetime.combine(self.effective_from, time(), tzinfo=SHANGHAI):
            raise ValueError("addition announcement must precede the effective session")
        if self.effective_to is not None:
            if self.effective_to <= self.effective_from or self.removal_announced_at is None:
                raise ValueError("invalid removal interval or missing removal announcement")
            if (self.removal_announced_at.utcoffset() is None
                    or self.removal_announced_at >= datetime.combine(
                        self.effective_to, time(), tzinfo=SHANGHAI)):
                raise ValueError("removal announcement must precede the effective session")
        elif self.removal_announced_at is not None:
            raise ValueError("removal announcement requires an effective removal date")

    def active_on(self, session: date) -> bool:
        return (self.effective_from <= session
                and (self.effective_to is None or session < self.effective_to)
                and self.announced_at <= signal_cutoff(session))

    def eligible_for_entry(self, signal: date, entry: date) -> bool:
        if entry <= signal:
            raise ValueError("entry session must follow the signal session")
        return self.active_on(signal) and not (
            self.effective_to is not None and self.effective_to <= entry
            and self.removal_announced_at <= signal_cutoff(signal)
        )


class HistoricalUniverse:
    def __init__(self, records: tuple[MemberInterval, ...], *, coverage_start: date,
                 coverage_end: date, expected_members: int = 300):
        if not records or coverage_start > coverage_end or expected_members <= 0:
            raise ValueError("empty membership or invalid coverage")
        self.records = records
        self.coverage_start = coverage_start
        self.coverage_end = coverage_end
        self.expected_members = expected_members
        grouped: dict[str, list[MemberInterval]] = {}
        for item in records:
            grouped.setdefault(item.symbol, []).append(item)
        for symbol, intervals in grouped.items():
            intervals.sort(key=lambda item: item.effective_from)
            for earlier, later in zip(intervals, intervals[1:]):
                if earlier.effective_to is None or earlier.effective_to > later.effective_from:
                    raise ValueError(f"overlapping membership intervals: {symbol}")

    def members_on(self, session: date) -> tuple[MemberInterval, ...]:
        if not self.coverage_start <= session <= self.coverage_end:
            raise ValueError(f"membership coverage unavailable for {session}")
        members = tuple(sorted((row for row in self.records if row.active_on(session)),
                               key=lambda row: row.symbol))
        if len(members) != self.expected_members:
            raise ValueError(f"{session}: expected {self.expected_members} members, got {len(members)}")
        return members


def load_universe(intervals_path: Path, provenance_path: Path) -> HistoricalUniverse:
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (provenance.get("format") != "stage17-membership-provenance-v1"
            or provenance.get("index_code") != "000300"
            or provenance.get("status") != "verified_historical_intervals"
            or provenance.get("baseline_verified") is not True
            or provenance.get("regular_and_temporary_changes_verified") is not True
            or not provenance.get("source_evidence")):
        raise ValueError("historical membership sources are not verified; current snapshot is insufficient")
    if hashlib.sha256(intervals_path.read_bytes()).hexdigest() != provenance.get("intervals_sha256"):
        raise ValueError("membership file hash mismatch")
    records = []
    with intervals_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["index_code"] != "000300":
                raise ValueError("unexpected index code")
            records.append(MemberInterval(
                symbol=row["symbol"], name=row["name"], exchange=row["exchange"],
                effective_from=date.fromisoformat(row["effective_from"]),
                effective_to=date.fromisoformat(row["effective_to"]) if row["effective_to"] else None,
                announced_at=_timestamp(row["announced_at"]),
                removal_announced_at=_timestamp(row["removal_announced_at"])
                if row["removal_announced_at"] else None,
                source=row["source"],
            ))
    return HistoricalUniverse(tuple(records),
                              coverage_start=date.fromisoformat(provenance["coverage_start"]),
                              coverage_end=date.fromisoformat(provenance["coverage_end"]))
