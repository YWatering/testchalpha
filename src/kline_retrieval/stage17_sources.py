"""Collect official CSI300 announcement evidence without declaring membership verified."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import date, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import requests
from bs4 import BeautifulSoup

BASE = "https://www.csindex.com.cn/csindex-home/announcement"


def announcement_candidate(title: str) -> bool:
    return bool(re.search(r"沪深\s*300|退市|退巿|终止上市|吸收合并|分立|临时调整指数样本", title))


def describe_detail(detail: dict) -> dict:
    text = BeautifulSoup(detail.get("content") or "", "html.parser").get_text(" ", strip=True)
    compact = re.sub(r"\s+", "", text)
    stated = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日收[市盘]后生效", compact)
    effective_after_close = date(*(int(value) for value in stated.groups())).isoformat() if stated else None
    contingent = bool(re.search(r"自[^。]{0,80}(?:退市|上市)日(?:起|之日起)", compact))
    return {"text": text, "effective_after_close": effective_after_close,
            "contingent_effective_date": contingent,
            "publish_date": detail["publishDate"],
            "publication_time_precision": "date_only",
            "membership_verified": False}


class OfficialEvidenceCollector:
    def __init__(self, root: Path, *, pause: float = 1.0):
        self.root = root.resolve()
        self.directory = self.root / "data/raw/stage17/csindex"
        self.pause = pause
        self.session = requests.Session()

    def fetch(self, name: str, url: str, *, payload: dict | None = None,
              headers: dict | None = None) -> tuple[bytes, dict]:
        path = self.directory / name
        provenance = path.with_suffix(path.suffix + ".source.json")
        method = "POST" if payload is not None else "GET"
        if path.exists() and provenance.exists():
            content = path.read_bytes()
            evidence = json.loads(provenance.read_text(encoding="utf-8"))
            if (evidence["sha256"] != hashlib.sha256(content).hexdigest()
                    or evidence["url"] != url or evidence["method"] != method
                    or evidence.get("payload") != payload):
                raise ValueError(f"cached evidence integrity mismatch: {path}")
            return content, evidence
        time.sleep(self.pause)
        response = self.session.request(method, url, json=payload, headers=headers, timeout=(5, 25))
        response.raise_for_status()
        content = response.content
        if not content:
            raise ValueError(f"empty official response: {url}")
        evidence = {"url": url, "method": method, "payload": payload,
                    "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
                    "local_file": str(path.relative_to(self.root))}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        provenance.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
        return content, evidence

    def collect(self, *, start_date: date, max_pages: int = 5,
                all_topics: bool = False) -> dict:
        catalog, catalog_evidence = [], []
        boundary_reached = False
        for page in range(1, max_pages + 1):
            payload = {"lang": "cn", "page": {"key": "", "page": page, "rows": 200,
                                              "desc": "", "sortBy": ""},
                       "classList": ["index"], "indexList": [],
                       "relatedTopics": [] if all_topics else ["index_rebalance"],
                       "typeList": ["announcement"]}
            prefix = "catalog-all" if all_topics else "catalog"
            content, evidence = self.fetch(f"{prefix}-{page}.json", BASE + "/queryAnnouncementByVonew",
                                           payload=payload)
            response = json.loads(content)
            if str(response.get("code")) != "200" or not response.get("success"):
                raise ValueError("official catalog request failed")
            items = response.get("data") or []
            if not items:
                raise ValueError("empty catalog is not evidence of no historical changes")
            dates = [date.fromisoformat(item["publishDate"]) for item in items]
            if dates != sorted(dates, reverse=True):
                raise ValueError("official catalog ordering changed; coverage not established")
            if catalog and dates[0] > date.fromisoformat(catalog[-1]["publishDate"]):
                raise ValueError("official catalog page boundary is not chronological")
            catalog.extend(items)
            catalog_evidence.append(evidence)
            if min(dates) < start_date:
                boundary_reached = True
                break
        if not boundary_reached:
            raise ValueError("catalog pagination did not reach the requested historical boundary")
        chosen = [item for item in catalog if date.fromisoformat(item["publishDate"]) >= start_date
                  and announcement_candidate(item["title"])]
        details, failures = [], []
        for item in chosen:
            identifier = item["id"]
            try:
                content, evidence = self.fetch(f"detail-{identifier}.json",
                                               BASE + f"/queryAnnouncementById?id={identifier}")
                response = json.loads(content)
                detail = response.get("data")
                if str(response.get("code")) != "200" or not isinstance(detail, dict):
                    raise ValueError("invalid official announcement detail")
                if detail.get("id") != identifier or detail.get("publishDate") != item["publishDate"]:
                    raise ValueError("official catalog/detail mismatch")
                record = {"id": identifier, "title": item["title"], "evidence": evidence,
                          **describe_detail(detail), "attachments": []}
                for position, attachment in enumerate(detail.get("enclosureList") or []):
                    url = attachment.get("fileUrl", "")
                    parsed = urlsplit(url)
                    if parsed.scheme != "https" or parsed.hostname != "oss-ch.csindex.com.cn":
                        raise ValueError("unexpected attachment source")
                    suffix = Path(unquote(parsed.path)).suffix.lower()
                    if suffix not in {".pdf", ".xlsx", ".xls"}:
                        raise ValueError(f"unsupported attachment format: {suffix}")
                    data, proof = self.fetch(f"attachment-{identifier}-{position}{suffix}", url)
                    if ((suffix == ".pdf" and not data.startswith(b"%PDF"))
                            or (suffix == ".xlsx" and not data.startswith(b"PK"))
                            or (suffix == ".xls" and not data.startswith(bytes.fromhex("d0cf11e0")))):
                        raise ValueError("attachment is not the stated document type")
                    record["attachments"].append(proof)
                details.append(record)
            except (requests.RequestException, OSError, ValueError, KeyError) as exc:
                failures.append({"id": identifier, "error": str(exc)[:300]})
        return {"format": "stage17-official-membership-evidence-v1",
                "status": "source_evidence_collected_membership_not_verified",
                "requested_start": str(start_date), "all_topics": all_topics,
                "catalog_boundary_reached": boundary_reached,
                "catalog_rows": len(catalog), "catalog_oldest": catalog[-1]["publishDate"],
                "catalog_latest": catalog[0]["publishDate"], "catalog_evidence": catalog_evidence,
                "candidate_announcement_count": len(chosen), "details": details,
                "failures": failures, "historical_pool_accepted": False,
                "backtest_performed": False}

    def collect_delistings(self) -> dict:
        page_url = "https://www.sse.com.cn/assortment/stock/list/delisting/"
        _, page = self.fetch("sse-delisting-page.html", page_url)
        parameters = {
            "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L", "isPagination": "true",
            "STOCK_CODE": "", "CSRC_CODE": "", "REG_PROVINCE": "",
            "STOCK_TYPE": "1,2,8", "COMPANY_STATUS": "3", "type": "inParams",
            "pageHelp.cacheSize": "1", "pageHelp.beginPage": "1",
            "pageHelp.pageSize": "500", "pageHelp.pageNo": "1", "pageHelp.endPage": "1",
        }
        url = requests.Request("GET", "https://query.sse.com.cn/commonQuery.do",
                               params=parameters).prepare().url
        content, evidence = self.fetch("sse-delisted.json", url,
                                       headers={"Referer": "https://www.sse.com.cn/"})
        response = json.loads(content)
        rows = response.get("result")
        total = (response.get("pageHelp") or {}).get("total")
        if not rows or total is None or int(total) != len(rows):
            raise ValueError("SSE delisting list is incomplete")
        return {"evidence": evidence, "page_evidence": page, "rows": len(rows),
                "date_field": "DELIST_DATE", "company_status_filter": "3",
                "records": [{"symbol": row["COMPANY_CODE"], "name": row["COMPANY_ABBR"],
                             "delisting_date": datetime.strptime(row["DELIST_DATE"], "%Y%m%d").date().isoformat()}
                            for row in rows if row["COMPANY_CODE"] in {"600837", "601989", "601059"}]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--start-date", default="2023-11-24")
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument("--all-topics", action="store_true")
    parser.add_argument("--delistings", action="store_true")
    args = parser.parse_args(argv)
    try:
        collector = OfficialEvidenceCollector(args.root)
        result = collector.collect(start_date=date.fromisoformat(args.start_date),
                                   max_pages=args.max_pages, all_topics=args.all_topics)
        if args.delistings:
            result["delistings"] = collector.collect_delistings()
        filename = "official_all_topics_evidence.json" if args.all_topics else "official_membership_evidence.json"
        output = args.root / "research/stage17" / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"catalog: {result['catalog_rows']}; details: {len(result['details'])}; failures: {len(result['failures'])}")
        print(output)
        return 1 if result["failures"] else 0
    except (requests.RequestException, OSError, ValueError, KeyError) as exc:
        print(f"official membership collection failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
