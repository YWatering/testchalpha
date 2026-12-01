"""Fetch a missing ETF control snapshot; never silently replace a frozen file."""

import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from kline_retrieval.stage15_etf_benchmark import (
    fetch_etf_daily, validate_snapshot_manifest, write_etf_snapshot,
)


def main():
    root = Path(__file__).resolve().parents[1]
    bars = root / 'data/raw/stage17/510300_daily.csv'
    manifest = root / 'research/stage17/etf_510300_snapshot.json'
    if bars.exists():
        if not manifest.is_file():
            raise ValueError('frozen ETF bars have no provenance; restore the manifest before continuing')
        validate_snapshot_manifest(bars, manifest, '510300')
    else:
        start, end = date(2023, 12, 29), date(2026, 11, 27)
        rows, provider_version = fetch_etf_daily('510300', start, end, endpoint='sina',
                                                 retries=3, retry_delay=1)
        with TemporaryDirectory(prefix='stage17-etf-') as directory:
            candidate, metadata = Path(directory) / 'bars.csv', Path(directory) / 'manifest.json'
            write_etf_snapshot(rows, candidate, metadata, symbol='510300', name='沪深300ETF',
                               provider_version=provider_version, endpoint='sina',
                               requested_start=start, requested_end=end)
            if manifest.exists():
                expected = json.loads(manifest.read_text())
                if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected['sha256']:
                    raise ValueError('download differs from the frozen ETF hash; no snapshot was replaced')
            bars.parent.mkdir(parents=True, exist_ok=True)
            bars.write_bytes(candidate.read_bytes())
            if not manifest.exists():
                manifest.write_bytes(metadata.read_bytes())
        validate_snapshot_manifest(bars, manifest, '510300')
    print(f'ETF control snapshot verified: {hashlib.sha256(bars.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
