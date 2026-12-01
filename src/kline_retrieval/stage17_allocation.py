"""Prediction-to-target allocation preview, not executable orders or returns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import date
from pathlib import Path

from .stage17_batch import BatchJournal
from .stage17_prediction import ENGINE, LABEL, readonly


def allocation_preview(rows, *, thresholds, initial_capital=1_000_000,
                       max_position_weight=.1, max_total_weight=1, expected_members=300):
    if (len(rows) != expected_members or len({row["symbol"] for row in rows}) != expected_members):
        raise ValueError("必须记录当周全部成员，不能用部分批次冒充完整股票池")
    if (not all(math.isfinite(value) for value in (initial_capital, max_position_weight, max_total_weight))
            or initial_capital <= 0 or not 0 < max_position_weight <= 1 or not 0 < max_total_weight <= 1):
        raise ValueError("无效的初始资金或仓位上限")
    if not thresholds or any(not math.isfinite(value) for value in thresholds) or len(set(thresholds)) != len(thresholds):
        raise ValueError("阈值必须有限、非空且不重复")
    predictions, unavailable, exclusions = {}, [], []
    for row in rows:
        symbol = row["symbol"]
        if row["status"] == "query_unavailable":
            unavailable.append({"symbol": symbol, "reason": row["reason"]})
            continue
        result = row["result"]
        if result["research"]["formal_backtest_allowed"] is not False:
            raise ValueError("仅接受明确标记的预览结果")
        if row["status"] == "insufficient_eligible_matches":
            unavailable.append({"symbol": symbol, "reason": "insufficient_eligible_matches"})
            continue
        if row["status"] != "preview_ok":
            raise ValueError("未知的预测状态")
        mean = result["statistics"]["5"]["weighted_mean"]
        if mean is None or not math.isfinite(mean):
            raise ValueError("有效预测的加权收益必须为有限值")
        qualification = result["research"]["entry_qualification"]
        expected = {"eligible": True, "known_removal": False, "pending_market_calendar": None}
        if qualification not in expected or result["research"]["eligible_for_entry"] is not expected[qualification]:
            raise ValueError("入场资格状态不一致")
        predictions[symbol] = mean
        if qualification != "eligible":
            exclusions.append({"symbol": symbol, "reason": qualification})
    excluded = {item["symbol"] for item in exclusions}
    plans = []
    for threshold in thresholds:
        selected = {symbol for symbol, mean in predictions.items() if mean >= threshold and symbol not in excluded}
        weight = min(max_position_weight, max_total_weight / len(selected)) if selected else 0
        total = min(max_total_weight, len(selected) * weight)
        plans.append({
            "threshold": threshold, "selected_count": len(selected), "single_target_weight": weight,
            "target_total_weight": total, "target_investment": initial_capital * total,
            "target_cash": initial_capital * (1 - total),
            "members": [{"symbol": row["symbol"], "prediction_status": row["status"],
                         "predicted_return": predictions.get(row["symbol"]),
                         "selected": row["symbol"] in selected,
                         "target_weight": weight if row["symbol"] in selected else 0,
                         "target_amount": initial_capital * weight if row["symbol"] in selected else 0}
                        for row in rows],
        })
    return {"status": "preview_only", "formal_backtest_performed": False,
            "scope": "first_allocation_from_cash_only_no_execution",
            "member_count": len(rows), "valid_predictions": len(predictions),
            "unavailable_predictions": unavailable, "entry_exclusions": exclusions,
            "parameters": {"initial_capital": initial_capital, "max_position_weight": max_position_weight,
                           "max_total_weight": max_total_weight, "threshold_comparator": ">="}, "plans": plans}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--journal", type=Path, default=Path("data/processed/stage17/colproj-preview-batch.sqlite3"))
    parser.add_argument("--total-weight", type=float, default=1)
    args = parser.parse_args()
    args.date = args.date.isoformat()
    root = Path(__file__).resolve().parents[2]
    path = (root / args.journal).resolve()
    if not path.is_relative_to(root / "data/processed/stage17") or not path.is_file():
        parser.error("a completed local preview journal is required")
    with readonly(path) as connection:
        identity = json.loads(connection.execute("SELECT value FROM run_meta WHERE key='identity'").fetchone()[0])
        rows = [json.loads(row[0]) for row in connection.execute(
            "SELECT payload FROM predictions WHERE signal_date=? ORDER BY symbol", (args.date,))]
    BatchJournal(path, identity).existing()
    contract = json.loads((root / "research/stage17/input_contract.json").read_text())
    required = {"historical_pool_accepted": False, "formal_backtest_allowed": False,
                "source_hash": contract["reconstructed_source_hash"], "raw_source_hash": contract["raw_source_hash"],
                "retrieval_engine": ENGINE, "prediction_label": LABEL}
    if (any(identity["research"].get(key) != value for key, value in required.items())
            or identity["parameters"]["model"] != "colproj"):
        raise ValueError("仓位联调输入不是当前ColProj候选预览")
    audit = json.loads((root / "research/stage17/candidate_membership_audit.json").read_text())
    pool = root / audit["weekly_pool_file"]
    if (hashlib.sha256(pool.read_bytes()).hexdigest() != identity["research"]["membership_sha256"]
            or audit["weekly_pool_sha256"] != identity["research"]["membership_sha256"]):
        raise ValueError("成员版本与预测断点不一致")
    with pool.open(encoding="utf-8-sig", newline="") as handle:
        expected = {row["symbol"] for row in csv.DictReader(handle) if row["signal_date"] == args.date}
    if {row["symbol"] for row in rows} != expected or len(expected) != 300:
        raise ValueError("缺少当周成员记录，先完成这一周的批量预测")
    config = json.loads((root / "research/stage17/research_config.json").read_text())
    result = allocation_preview(rows, thresholds=config["threshold_grid"],
                                initial_capital=config["initial_capital"],
                                max_position_weight=config["max_position_weight"], max_total_weight=args.total_weight)
    with readonly(root / contract["database"]) as connection:
        metadata = dict(connection.execute("SELECT key,value FROM dataset_meta"))
        if (metadata.get("source_hash") != contract["raw_source_hash"] or
                metadata.get("reconstructed_source_hash") != contract["reconstructed_source_hash"]):
            raise ValueError("覆盖诊断行情已改变，不能混用预测断点")
        for item in result["unavailable_predictions"]:
            count, signal_present = connection.execute("""
                SELECT COUNT(*),COALESCE(SUM(date=?),0) FROM daily_bars
                WHERE symbol=? AND date<=? AND reconstructed_open>0
                  AND reconstructed_high>0 AND reconstructed_low>0 AND reconstructed_close>0
            """, (args.date, item["symbol"], args.date)).fetchone()
            item["valid_history_observations"] = count
            item["signal_reconstructed_bar_present"] = bool(signal_present)
    result.update(signal_date=args.date, identity=identity)
    folder = root / "data/processed/stage17"
    suffix = f"{args.date}-g{args.total_weight:g}"
    (folder / f"allocation-{suffix}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (folder / f"allocation-{suffix}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["threshold", "symbol", "prediction_status", "predicted_return", "selected", "target_weight", "target_amount"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for plan in result["plans"]:
            writer.writerows({"threshold": plan["threshold"], **row} for row in plan["members"])
    report = ["# 阶段十七周频预测与仓位联调", "", "**状态：候选历史池预览，不是正式回测，不是投资建议。**", "",
              f"信号日：{args.date}；模型：ColProj。全部300只候选均保留记录，有效预测{result['valid_predictions']}只，"
              f"不可预测{len(result['unavailable_predictions'])}只，入场资格排除{len(result['entry_exclusions'])}只。", "",
              "本表模拟从100万元纯现金开始的首次目标分配，不是实际成交；没有旧持仓，也未扣费用或按整手取整。"
              "预测采用网站同一服务和下一交易日开盘至市场第5交易日收盘的历史标签，未按查询自身未来收益筛选信号。", "",
              f"单股目标上限{result['parameters']['max_position_weight']:.0%}，总目标上限{args.total_weight:.0%}，比较符号为大于等于。", "",
              "| 预测阈值 | 达标股票数 | 每只目标比例 | 目标投入（元） | 目标现金（元） |",
              "| --- | --- | --- | --- | --- |"]
    report.extend(f"| {plan['threshold']:.1%} | {plan['selected_count']} | {plan['single_target_weight']:.2%} | "
                  f"{plan['target_investment']:,.2f} | {plan['target_cash']:,.2f} |" for plan in result["plans"])
    if result["unavailable_predictions"] or result["entry_exclusions"]:
        report.extend(["", "## 未进入目标分配的原因", ""])
        report.extend(f"- `{item['symbol']}`：{item['reason']}。"
                      for item in result["unavailable_predictions"] + result["entry_exclusions"])
        report.extend(f"- `{item['symbol']}`：截至信号日有{item['valid_history_observations']}条正值重建OHLC记录，"
                      f"信号日行情{'存在' if item['signal_reconstructed_bar_present'] else '缺失'}；图像需400条历史观测。"
                      for item in result["unavailable_predictions"])
    report.extend(["", "## 限制与追溯", "", "- 本次仅完成一个信号周的技术联调，没有生成累计收益、回撤或最优阈值结论。",
                   "- 候选历史成份池的独立起点及调整完整性仍未验收；行情缺口、ST筛选和公司行为口径继续保留披露。",
                   "- 不能预测的成员不填0，不从300只分母中删除；不满足入场资格的预测不进入仓位计划。",
                   "- 已有连续组合引擎另行处理旧持仓未卖出、现金预算、费用、整手和成交限制，本表不能替代它。",
                   f"- 原始价格源：`{identity['research']['raw_source_hash']}`。",
                   f"- 重建价格源：`{identity['research']['source_hash']}`。",
                   f"- 成份池SHA256：`{identity['research']['membership_sha256']}`。",
                   f"- ColProj索引版本：`{identity['index_version']}`。",
                   f"- 完整逐股目标与预测留在本地：`data/processed/stage17/allocation-{suffix}.csv`。", ""])
    report_path = root / "research/stage17" / f"周频预测与仓位联调-{suffix}.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Allocation preview: {report_path}")


if __name__ == "__main__":
    main()
