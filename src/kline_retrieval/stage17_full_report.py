"""Finish the entire candidate preview without promoting unverified evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from statistics import mean

from .stage15_etf_benchmark import load_etf_snapshot, validate_snapshot_manifest
from .stage15_portfolio import CostConfig, simulate_portfolio
from .stage15_weekly import build_weekly_schedule, load_market_dates
from .stage17_allocation import allocation_preview
from .stage17_batch import encoded, validate_row
from .stage17_prediction import readonly
from .stage17_portfolio import portfolio_valuation_dates
from .stage17_replay import audit_daily_account, continuous_preview, load_inputs, write_outputs


def allocation_cases(runs):
    """Keep a real example of each small selection count; never invent a week."""
    cases = {}
    for run in runs:
        if run['name'] != 'colproj':
            continue
        for week in run['result']['weekly']:
            count = week['selected_count']
            key = run['total_weight'], count
            if count > 5 or key in cases:
                continue
            fills = [trade for trade in run['result']['trades']
                     if str(trade.signal_date) == week['signal_date']]
            cases[key] = {
                'total_weight': run['total_weight'], 'selected_count': count,
                'threshold': run['threshold'], 'signal_date': week['signal_date'],
                'pre_trade_equity': week['pre_trade_equity'],
                'target_amount': week['pre_trade_equity'] * week['target_total_weight'],
                'target_cash': week['pre_trade_equity'] * (1 - week['target_total_weight']),
                'buy_notional': sum(trade.notional for trade in fills if trade.action == 'buy'),
                'post_trade_total_weight': week['post_trade_total_weight'],
                'cash_end': week['cash_end'], 'holding_count': week['holding_count'],
                'blocked_trade_count': week['blocked_trade_count'],
                'blocked_reasons': dict(Counter(trade.reason for trade in fills
                                               if trade.price is None or trade.quantity <= 0)),
            }
    return [cases[key] for key in sorted(cases)]


def weekly_threshold_selection_counts(runs, prediction_only_dates):
    """Return one audited selection-count row per signal week and threshold."""
    strategy_runs = [run for run in runs if run['name'] == 'colproj']
    if not strategy_runs:
        raise ValueError('weekly selection counts require ColProj strategy runs')
    by_threshold = {}
    for run in strategy_runs:
        threshold = run['threshold']
        observations = [(week['signal_date'], week['selected_count'])
                        for week in run['result']['weekly']]
        if threshold in by_threshold and by_threshold[threshold] != observations:
            raise ValueError('selection counts differ across total-weight caps')
        by_threshold[threshold] = observations
    thresholds = sorted(by_threshold)
    reference_dates = [day for day, _ in by_threshold[thresholds[0]]]
    if any([day for day, _ in by_threshold[value]] != reference_dates for value in thresholds):
        raise ValueError('threshold runs use different signal calendars')
    counts = {value: dict(by_threshold[value]) for value in thresholds}
    rows = [{'signal_date': day, 'label_complete': True,
             'counts': [{'threshold': value, 'selected_count': counts[value][day]}
                        for value in thresholds]}
            for day in reference_dates]
    known_dates = set(reference_dates)
    for day in prediction_only_dates:
        if day in known_dates:
            raise ValueError('prediction-only date is already present in evaluated strategy weeks')
        rows.append({'signal_date': day, 'label_complete': False,
                     'counts': [{'threshold': value, 'selected_count': None}
                                for value in thresholds]})
    return sorted(rows, key=lambda row: row['signal_date'])


def annual_returns(result):
    previous = result['parameters']['initial_capital']
    years = {}
    for row in result['daily']:
        year = row['date'][:4]
        if year not in years:
            years[year] = {'year': year, 'start_valuation_date': row['date'], 'start_equity': previous}
        years[year].update(end_valuation_date=row['date'], end_equity=row['equity'])
        previous = row['equity']
    return [item | {'net_return': item['end_equity'] / item['start_equity'] - 1}
            for item in years.values()]


def prediction_diagnostics(rows_by_week, schedule, bars, thresholds):
    """Read future labels for evaluation only, never to select predictions."""
    records, missing = [], Counter()
    for week in schedule:
        for row in rows_by_week[week.signal_date]:
            if row['status'] != 'preview_ok':
                missing[row['status']] += 1
                continue
            symbol = row['symbol']
            entry, exit_bar = bars.get((symbol, week.entry_date)), bars.get((symbol, week.exit_date))
            if entry is None or exit_bar is None:
                missing['realized_label_missing'] += 1
                continue
            records.append({'signal_date': str(week.signal_date), 'symbol': symbol,
                            'entry_eligible': row['result']['research']['eligible_for_entry'],
                            'predicted_return': row['result']['statistics']['5']['weighted_mean'],
                            'realized_gross_return': exit_bar.close / entry.open - 1})

    def summarize(selected):
        count = len(selected)
        if not count:
            return dict(stock_weeks=0, **{key: None for key in (
                'predicted_mean', 'realized_gross_mean', 'realized_positive_fraction',
                'direction_accuracy', 'mae', 'rmse', 'pooled_pearson')})
        predicted = [row['predicted_return'] for row in selected]
        realized = [row['realized_gross_return'] for row in selected]
        px, ry = mean(predicted), mean(realized)
        denominator = math.sqrt(sum((x - px) ** 2 for x in predicted) * sum((y - ry) ** 2 for y in realized))
        return {'stock_weeks': count, 'predicted_mean': px, 'realized_gross_mean': ry,
                'realized_positive_fraction': sum(y > 0 for y in realized) / count,
                'direction_accuracy': sum((x > 0) == (y > 0) for x, y in zip(predicted, realized)) / count,
                'mae': mean(abs(x - y) for x, y in zip(predicted, realized)),
                'rmse': math.sqrt(mean((x - y) ** 2 for x, y in zip(predicted, realized))),
                'pooled_pearson': (sum((x - px) * (y - ry) for x, y in zip(predicted, realized)) / denominator
                                   if denominator else None)}
    return {'descriptive_only': True, 'future_labels_used_for_selection': False,
            'missing_counts': dict(missing), 'all_predictions': summarize(records),
            'thresholds': [{'threshold': value, **summarize([
                row for row in records if row['entry_eligible'] and row['predicted_return'] >= value])}
                           for value in thresholds]}, records


def simulate_etf_control(schedule, bars, market_dates, *, initial_capital, costs):
    valuations = portfolio_valuation_dates(schedule)
    required = {day for day in market_dates if schedule[0].signal_date <= day <= max(valuations.values())}
    if any(('510300', day) not in bars for day in required):
        raise ValueError('ETF does not cover every stock-market valuation session')
    signals = {week.signal_date: [{'symbol': '510300', 'signal_date': week.signal_date,
                                  'entry_date': week.entry_date, 'exit_date': week.exit_date,
                                  'predicted_return': 1.0, 'signal_strength': None}]
               for week in schedule}
    account = simulate_portfolio(
        signals, bars, {'510300': 'ETF'}, market_dates, threshold=0, min_signal_strength=None,
        initial_capital=initial_capital, costs=replace(costs, stamp_duty_rate=0), rebalance=False,
        max_position_weight=1, max_total_weight=1, open_only_execution=True,
        weekly_schedule={week.signal_date: (week.entry_date, week.exit_date) for week in schedule},
        valuation_dates=valuations)
    if len(account['weekly']) != len(schedule):
        raise ValueError('ETF silently omitted a signal week')
    return {'result': account, 'accounting_audit': audit_daily_account(account, bars, market_dates),
            'selection_rule': '510300_buy_and_hold_raw_price_return',
            'single_position_cap_exempted': True, 'assumed_stamp_duty_rate': 0,
            'cash_dividend_total_return': False}


def verify_complete_journal(journal, members, identity):
    """Require every expected row, including unavailable and pending-outcome rows."""
    expected = {(row['signal_date'], row['symbol']) for row in members}
    if not expected or len(expected) != len(members):
        raise ValueError('weekly member keys are empty or duplicated')
    observed, weekly, missing, digests = set(), {}, Counter(), []
    with readonly(journal) as connection:
        stored = json.loads(connection.execute("SELECT value FROM run_meta WHERE key='identity'").fetchone()[0])
        if stored != identity:
            raise ValueError('journal identity differs from replay input')
        for day, symbol, status, payload, digest in connection.execute(
                'SELECT signal_date,symbol,status,payload,payload_sha256 FROM predictions ORDER BY signal_date,symbol'):
            key = day, symbol
            if key not in expected or key in observed or hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError('unexpected, duplicate or corrupted prediction row')
            row = json.loads(payload)
            validate_row(row, symbol, day, identity)
            if status != row['status']:
                raise ValueError('journal status differs from its payload')
            observed.add(key)
            weekly.setdefault(day, Counter())[status] += 1
            if status != 'preview_ok':
                missing[(symbol, status, row.get('reason', status))] += 1
            digests.append([day, symbol, digest])
    if observed != expected:
        raise ValueError(f'incomplete prediction journal: missing {len(expected - observed)} stock-weeks')
    return {'recorded_stock_weeks': len(observed), 'signal_week_count': len(weekly),
            'status_counts': dict(sum(weekly.values(), Counter())),
            'weekly': [{'signal_date': day, 'member_count': sum(counts.values()),
                        **{key: counts[key] for key in ('preview_ok', 'query_unavailable', 'insufficient_eligible_matches')}}
                       for day, counts in sorted(weekly.items())],
            'unavailable': [{'symbol': symbol, 'status': status, 'reason': reason, 'stock_weeks': count}
                            for (symbol, status, reason), count in sorted(missing.items())],
            'all_payloads_sha256': hashlib.sha256(encoded(digests).encode()).hexdigest()}


def write_complete_report(root, result, provenance, coverage, *, prediction_only_dates,
                          unlimited=None, etf=None, diagnostics=None):
    validation_path = root / 'research/stage17/membership_validation.json'
    membership_validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    historical_pool_accepted = membership_validation.get('historical_pool_accepted') is True
    replay = write_outputs(root, result, provenance)
    folder = root / 'data/processed/stage17' / f"continuous-preview-{provenance['start']}_{provenance['end']}"
    for name, rows in [('full_weekly_coverage', coverage['weekly']), ('full_prediction_unavailable', coverage['unavailable'])]:
        if rows:
            with (folder / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    weekly_selection_counts = weekly_threshold_selection_counts(result['runs'], prediction_only_dates)
    manifest = {'format': 'stage17-full-preview-report-v1',
                'status': ('full_verified_membership_preview_formal_execution_pending'
                           if historical_pool_accepted else 'full_candidate_preview_only'),
                'full_candidate_prediction_completed': True, 'formal_stage17_accepted': False,
                'historical_pool_accepted': historical_pool_accepted,
                'formal_backtest_performed': False,
                'prediction_only_dates': prediction_only_dates, 'coverage': coverage,
                'provenance': provenance, 'replay_report': str(replay.relative_to(root)),
                'local_ledgers': str(folder.relative_to(root)),
                'membership_validation': (str(validation_path.relative_to(root))
                                          if historical_pool_accepted else None),
                'small_selection_cases': allocation_cases(result['runs']),
                'weekly_threshold_selection_counts': weekly_selection_counts,
                'unresolved': ['ST-filter survivorship and missing member 600745',
                               'share adjustments and cash-dividend total returns',
                               'historical trading status and board-specific order rules',
                               'old-pool isolated comparison'],
                'runs': [{'name': run['name'], 'threshold': run['threshold'], 'total_weight': run['total_weight'],
                          'annual_returns': annual_returns(run['result']),
                          'metrics': run['result']['metrics'], 'parameters': run['result']['parameters']}
                         for run in result['runs']]}
    if unlimited is not None:
        manifest['uncapped_report'] = str(write_outputs(root, unlimited, provenance).relative_to(root))
        manifest['uncapped_runs'] = [
            {'name': run['name'], 'threshold': run['threshold'], 'total_weight': run['total_weight'],
             'metrics': run['result']['metrics']} for run in unlimited['runs']]
    if diagnostics is not None:
        manifest['prediction_diagnostics'] = diagnostics
    if etf is not None:
        manifest['etf_control'] = {key: value for key, value in etf.items() if key != 'result'}
        manifest['etf_control']['metrics'] = etf['result']['metrics']
        manifest['etf_control']['annual_returns'] = annual_returns(etf['result'])
        for category in ('weekly', 'daily', 'trades', 'positions'):
            records = [asdict(row) if category == 'trades' else row for row in etf['result'][category]]
            if records:
                with (folder / f'etf-510300-{category}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
    target = root / 'research/stage17/阶段十七全区间预览报告.md'
    content = ['# 阶段十七全区间预览报告', '',
               '**全区间计算和历史成员交叉核验已完成，但公司行为、历史ST覆盖和成交规则仍未验收。以下不是正式可投资回测结论。**', '',
               '## 范围与结论', '',
               f"- 预测共{coverage['signal_week_count']}周、{coverage['recorded_stock_weeks']:,}个股票—周，全部成员均保留记录。",
               f"- 预测状态：{coverage['status_counts']}；不可预测不是零收益，不从成员分母删除。",
               f"- 连续账户使用{provenance['start']}至{provenance['end']}的完整信号周，期末估值{provenance['valuation_end']}。",
               f"- 仅作预测、未计入已实现收益评价的信号日：{', '.join(prediction_only_dates) or '无'}。",
               '- 使用阶段16最新数据库、重建OHLC及网站共享ColProj服务；CNN暂缓，不添加切分验证。',
               '- 六档阈值是同区间敏感性比较，不能据全样本排名宣称最优阈值或独立样本外有效。', '',
               f"- 预测参数：`{provenance['identity'].get('parameters', {})}`。以形态距离的指数归一化权重计算历史交易5日收益均值，不额外设置稳定性入选门槛。近似均值区间不是已校准的未来收益预测保证。", '',
               '## 数据和来源限制', '',
               '- 历史成份池以官方调整公告为主链，并由2024年1月独立归档起点、7个中间/末端快照及2026年11月官方锚交叉核验；150周正式名单与此前预测使用名单完全一致。起点归档的上游为WGLH二级来源，已在核验文件中单独披露。',
               '- 行情导出剔除ST，无法保证历史成员无生存者偏差；600745完全缺行情。缺失成员仍留在预测覆盖与同池基准候选中。',
               '- 收益标签为下一交易日原始开盘至市场第5交易日原始收盘；历史标签在查询时必须已可见。查询自身未来收益不参与入选。',
               '- 1,205个可绘图查询缺旧索引键，可现场生成查询特征；但历史相似候选仍受既有索引未来20日可得门槛限制，本轮未重建索引消除此限制。',
               '- 原始股数尚未处理送转，价格收益未计入现金分红；日线成交限制、统一100股整手仍是近似，不能替代完整成交与总回报复核。', '',
               '## 补充收益风险指标', '',
               '年化按既有引擎的每年52个周度观察折算，属于描述性指标，不是保证未来收益。周胜率指账户净收益大于零的周数占比，不是跑赢基准比例。', '',
               '| 总目标上限 | 策略 | 年化收益 | 年化周波动 | 周胜率 | 累计换手率 |',
               '| --- | --- | --- | --- | --- | --- |']
    for run in result['runs']:
        metric = run['result']['metrics']
        name = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        content.append(f"| {run['total_weight']:.0%} | {name} | {metric['annualized_return']:.2%} | "
                       f"{metric['annualized_volatility']:.2%} | {metric['weekly_win_rate']:.2%} | {metric['total_turnover']:.2%} |")
    content.extend(['', '## 自然年收益分解', '',
                    '以逐交易日净值按自然年分组，跨年收益衔接上一年的最后收盘净值。首末年仅覆盖本研究实际可用日期，不将不足一年折算成全年收益，也不构成切分验证。', '',
                    '| 总目标上限 | 策略 | 年度 | 估值起日 | 估值止日 | 该段净收益 |',
                    '| --- | --- | --- | --- | --- | --- |'])
    for run in manifest['runs']:
        name = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        for item in run['annual_returns']:
            content.append(f"| {run['total_weight']:.0%} | {name} | {item['year']} | {item['start_valuation_date']} | "
                           f"{item['end_valuation_date']} | {item['net_return']:.3%} |")
    if etf is not None:
        for item in manifest['etf_control']['annual_returns']:
            content.append(f"| ETF豁免 | 510300 | {item['year']} | {item['start_valuation_date']} | "
                           f"{item['end_valuation_date']} | {item['net_return']:.3%} |")
    if diagnostics is not None:
        metric = diagnostics['all_predictions']
        content.extend(['', '## 预测与实际毛收益', '',
                        f"已保存的有效预测中，有{metric['stock_weeks']:,}个股票—周能取得下一开盘至市场第5日收盘真实标签；缺失分类为{diagnostics['missing_counts']}。",
                        '以下是股票—周等权描述统计，不是组合扣费收益；同周股票相关、跨周标签可能重叠，不能把所有行视作独立样本。真实标签只在事后评价中读取，未用于产生信号。零收益在方向统计中归为非正。', '',
                        '| 阈值 | 可评估入选股票周数 | 预测均值 | 实际毛收益均值 | 实际正收益占比 | MAE | RMSE |',
                        '| --- | --- | --- | --- | --- | --- | --- |'])
        for item in diagnostics['thresholds']:
            values = [f"{item[key]:.3%}" if item[key] is not None else '无样本'
                      for key in ('predicted_mean', 'realized_gross_mean', 'realized_positive_fraction', 'mae', 'rmse')]
            content.append(f"| {item['threshold']:.1%} | {item['stock_weeks']:,} | " + ' | '.join(values) + ' |')
    content.extend(['', '## 入选与执行覆盖', '',
                    '入选信号按股票—周计数，同一股票多周达标分别累计；不同于去重股票数或成交笔数。现金比例为各周末现金占当周净资产的均值，不是初始100万元的占比。', '',
                    '| 总目标上限 | 策略 | 入选股票周数 | 无达标周数 | 1至5只达标周数 | 成交笔数 | 受阻笔数 |',
                    '| --- | --- | --- | --- | --- | --- | --- |'])
    for run in result['runs']:
        weeks, metric = run['result']['weekly'], run['result']['metrics']
        name = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        content.append(f"| {run['total_weight']:.0%} | {name} | {sum(week['selected_count'] for week in weeks):,} | "
                       f"{sum(week['selected_count'] == 0 for week in weeks)} | "
                       f"{sum(1 <= week['selected_count'] <= 5 for week in weeks)} | "
                       f"{metric['executed_trade_count']:,} | {metric['blocked_trade_count']:,} |")
    selection_thresholds = [item['threshold'] for item in weekly_selection_counts[0]['counts']]
    content.extend(['', '## 每周各阈值入选股票数量', '',
                    '入选指预测有效、下一执行日资格允许，且预测5日收益率达到对应阈值。组合目标上限100%和90%只影响目标仓位，不改变入选数量，因此本表只列一套计数。最后一个仅有预测、下一执行日资格尚未确认的信号周以“—”表示，不填0。'])
    for year in sorted({row['signal_date'][:4] for row in weekly_selection_counts}):
        content.extend(['', f'### {year}年', '',
                        '| 信号日 | ' + ' | '.join(f'≥{value:.1%}' for value in selection_thresholds) + ' |',
                        '| --- | ' + ' | '.join('---' for _ in selection_thresholds) + ' |'])
        for row in weekly_selection_counts:
            if not row['signal_date'].startswith(year):
                continue
            values = [('—' if item['selected_count'] is None else str(item['selected_count']))
                      for item in row['counts']]
            content.append(f"| {row['signal_date']} | " + ' | '.join(values) + ' |')
    content.extend(['', '## 少量入选的真实案例', '',
                    '每个组合上限、每种0至5只达标情形最多列一例。目标金额按开盘调仓前净资产计算，不包含费用；本周买入额是增量成交，不等于全部目标持仓市值。期末现金已受费用及买卖影响。没有出现的情形不伪造为真实案例，边界另由合成测试覆盖。', '',
                    '| 总上限 | 信号日 | 阈值 | 达标数 | 调仓前权益元 | 目标投入元 | 目标现金元 | 买入成交元 | 成交后股票占比 | 期末现金元 | 受阻笔数 |',
                    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |'])
    for case in manifest['small_selection_cases']:
        content.append(f"| {case['total_weight']:.0%} | {case['signal_date']} | {case['threshold']:.1%} | "
                       f"{case['selected_count']} | {case['pre_trade_equity']:,.2f} | {case['target_amount']:,.2f} | "
                       f"{case['target_cash']:,.2f} | {case['buy_notional']:,.2f} | "
                       f"{case['post_trade_total_weight']:.2%} | {case['cash_end']:,.2f} | {case['blocked_trade_count']} |")
    content.append('')
    for case in manifest['small_selection_cases']:
        if case['blocked_reasons']:
            content.append(f"- {case['signal_date']}、阈值{case['threshold']:.1%}、总上限{case['total_weight']:.0%}的受阻原因：{case['blocked_reasons']}。")
    if unlimited is not None:
        controls = {run['threshold']: run for run in unlimited['runs'] if run['name'] == 'colproj'}
        content.extend(['', '## 单股上限的隔离对照', '',
                        '两组共用相同预测、日期、初始资金、费用及100%组合目标上限，只将单股目标上限从10%改为100%。取消单股上限仅用于解释集中风险，不是默认策略。', '',
                        '| 阈值 | 有限仓收益 | 无单股上限收益 | 有限仓日度回撤 | 无单股上限日度回撤 |',
                        '| --- | --- | --- | --- | --- |'])
        for run in result['runs']:
            if run['name'] != 'colproj' or run['total_weight'] != 1:
                continue
            limited, control = run['result']['metrics'], controls[run['threshold']]['result']['metrics']
            content.append(f"| {run['threshold']:.1%} | {limited['cumulative_return']:.2%} | "
                           f"{control['cumulative_return']:.2%} | {limited['daily_max_drawdown']:.2%} | {control['daily_max_drawdown']:.2%} |")
    if etf is not None:
        metric = etf['result']['metrics']
        content.extend(['', '## 独立宽基ETF对照', '',
                        '510300从首次执行日开盘买入并持有，单一宽基ETF豁免单股10%上限；按同一100万元、佣金、滑点和整手规则模拟，假设印花税为零。原始价格收益未含现金分红，不是沪深300官方总收益指数。',
                        f"ETF区间收益{metric['cumulative_return']:.2%}，日度收盘回撤{metric['daily_max_drawdown']:.2%}，成本{metric['total_transaction_cost']:,.2f}元。", '',
                        '| 总目标上限 | 阈值 | 策略净收益 | ETF净收益 | 累计收益差（百分点） |',
                        '| --- | --- | --- | --- | --- |'])
        for run in result['runs']:
            if run['name'] == 'colproj':
                value = run['result']['metrics']['cumulative_return']
                content.append(f"| {run['total_weight']:.0%} | {run['threshold']:.1%} | {value:.2%} | "
                               f"{metric['cumulative_return']:.2%} | {100 * (value - metric['cumulative_return']):+.2f} |")
    content.extend(['', '## 逐周覆盖', '',
                    '| 信号日 | 应有成员 | 有效预测 | 查询不可用 | 合格匹配不足 |',
                    '| --- | --- | --- | --- | --- |'])
    content.extend(f"| {row['signal_date']} | {row['member_count']} | {row['preview_ok']} | "
                   f"{row['query_unavailable']} | {row['insufficient_eligible_matches']} |" for row in coverage['weekly'])
    replay_lines = replay.read_text(encoding='utf-8').splitlines()[1:]
    if historical_pool_accepted:
        replacements = {
            '- 历史池为公告反推候选，独立起点和调整完整性尚未验收；ST筛选、历史交易状态、公司行为及分红总回报仍有限制。':
                '- 历史成员区间已由独立起点和7个中间/末端快照交叉核验；起点为同期二级归档，ST筛选、历史交易状态、公司行为及分红总回报仍有限制。',
            '- 正式阶段17仍需完成历史池、公司行为及成交约束复核；全量计算状态须另按完整研究日历和全部预测记录核验，不能仅根据本报告有收益就认定完成。':
                '- 历史池核验已经完成；正式阶段17仍需完成公司行为、现金分红、历史交易状态及成交约束复核，不能仅根据本报告有收益就认定完成。',
        }
        replay_lines = [replacements.get(line, line) for line in replay_lines]
    content.extend(['', '## 连续账户完整对照', '', *replay_lines,
                    '', '## 尚未满足的正式验收项', '',
                    '- 历史成员区间已完成交叉核验；起点快照为同期二级归档，需在论文或正式报告中披露来源层级。',
                    '- 公司行为与现金分红、历史ST及停复牌、板块申报规则；不得用收益率重建图像代替持仓股数处理。',
                    '- 旧50只池与新历史池的模型、价格版本及标签存在变化，未完成只改变股票池的隔离对照，不能将旧报告与本报告的收益差全部归因于换池。',
                    '- 当前产物是一份全区间候选预览，正式阶段十七继续标为未验收。', '',
                    '## 全量预测追溯', '',
                    f"- 全记录哈希：`{coverage['all_payloads_sha256']}`。",
                    '- 完整预测、逐股目标及账户明细仅保存在本地，不上传授权行情或逐条匹配到公开仓库。', ''])
    target.write_text('\n'.join(content), encoding='utf-8')
    (root / 'research/stage17/full_preview_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, default=Path('data/processed/stage17/colproj-preview-batch.sqlite3'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    journal = (root / args.journal).resolve()
    if not journal.is_relative_to(root / 'data/processed/stage17') or not journal.is_file():
        parser.error('requires an existing local stage17 journal')
    audit = json.loads((root / 'research/stage17/candidate_membership_audit.json').read_text())
    validation_path = root / 'research/stage17/membership_validation.json'
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    if validation.get('historical_pool_accepted') is True:
        pool = root / 'research/stage17/membership/weekly_pool.csv'
        if hashlib.sha256(pool.read_bytes()).hexdigest() != validation['formal_weekly_pool_sha256']:
            raise ValueError('verified historical pool changed')
    else:
        pool = root / audit['weekly_pool_file']
        if (not pool.resolve().is_relative_to(root / 'data/processed/stage17')
                or hashlib.sha256(pool.read_bytes()).hexdigest() != audit['weekly_pool_sha256']):
            raise ValueError('candidate pool changed')
    with pool.open(encoding='utf-8-sig', newline='') as handle:
        members = list(csv.DictReader(handle))
    days = sorted({date.fromisoformat(row['signal_date']) for row in members})
    contract = json.loads((root / 'research/stage17/input_contract.json').read_text())
    with readonly(root / contract['database']) as connection:
        calendar = build_weekly_schedule(load_market_dates(connection), start_date=days[0], end_date=days[-1])
    if days != [week.signal_date for week in calendar]:
        raise ValueError('pool does not cover the complete market signal calendar')
    complete = [week for week in calendar if week.label_complete]
    rows, pool_by_week, schedule, bars, boards, sessions, provenance = load_inputs(
        root, journal, complete[0].signal_date, complete[-1].signal_date)
    coverage = verify_complete_journal(journal, members, provenance['identity'])
    config = json.loads((root / 'research/stage17/research_config.json').read_text())
    if config['models'] != ['colproj']:
        raise ValueError('only active ColProj scope is supported')
    result = continuous_preview(
        rows, pool_by_week, schedule, bars, boards, sessions,
        thresholds=config['threshold_grid'], total_weights=[config['max_total_weight'], config['optional_total_weight_comparison']],
        initial_capital=config['initial_capital'], max_position_weight=config['max_position_weight'],
        costs=CostConfig(**config['costs']))
    diagnostics, evaluated = prediction_diagnostics(rows, schedule, bars, config['threshold_grid'])
    unlimited = continuous_preview(
        rows, pool_by_week, schedule, bars, boards, sessions,
        thresholds=config['threshold_grid'], total_weights=[1],
        initial_capital=config['initial_capital'], max_position_weight=1,
        costs=CostConfig(**config['costs']))
    limited_baseline = next(run['result'] for run in result['runs']
                            if run['name'] == 'member_equal_weight' and run['total_weight'] == 1)
    control_baseline = next(run['result'] for run in unlimited['runs'] if run['name'] == 'member_equal_weight')
    if any(limited_baseline[key] != control_baseline[key] for key in ('weekly', 'daily', 'trades')):
        raise ValueError('300-member equal-weight control changed when its inactive single-name cap was relaxed')
    etf_path = root / 'data/raw/stage17/510300_daily.csv'
    etf_manifest = root / 'research/stage17/etf_510300_snapshot.json'
    validate_snapshot_manifest(etf_path, etf_manifest, '510300')
    etf_bars, _, etf_hash = load_etf_snapshot(etf_path, '510300')
    etf = simulate_etf_control(schedule, etf_bars, sessions,
                               initial_capital=config['initial_capital'], costs=CostConfig(**config['costs']))
    etf['source_sha256'] = etf_hash
    etf['source_manifest'] = str(etf_manifest.relative_to(root))
    allocation_rows = []
    for cap in (config['max_total_weight'], config['optional_total_weight_comparison']):
        for day, predictions in sorted(rows.items()):
            allocation = allocation_preview(predictions, thresholds=config['threshold_grid'],
                                             initial_capital=config['initial_capital'],
                                             max_position_weight=config['max_position_weight'], max_total_weight=cap)
            allocation_rows.extend({'signal_date': str(day), 'total_weight_cap': cap,
                                    **{key: value for key, value in plan.items() if key != 'members'}}
                                   for plan in allocation['plans'])
    with (root / 'data/processed/stage17/full_initial_cash_allocation.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(allocation_rows[0]))
        writer.writeheader()
        writer.writerows(allocation_rows)
    with (root / 'data/processed/stage17/full_prediction_evaluation.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evaluated[0]))
        writer.writeheader()
        writer.writerows(evaluated)
    report = write_complete_report(root, result, provenance, coverage,
                                   prediction_only_dates=[str(week.signal_date) for week in calendar if not week.label_complete],
                                   unlimited=unlimited, etf=etf, diagnostics=diagnostics)
    config['status'] = ('full_verified_membership_preview_completed_formal_execution_pending'
                        if validation.get('historical_pool_accepted') is True
                        else 'full_candidate_preview_completed_formal_acceptance_pending')
    config['membership_validation'] = {
        'historical_pool_accepted': validation.get('historical_pool_accepted') is True,
        'formal_backtest_performed': False,
        'report': str(validation_path.relative_to(root)) if validation else None,
        'formal_weekly_pool': ('research/stage17/membership/weekly_pool.csv'
                               if validation.get('historical_pool_accepted') is True else None),
    }
    config['batch_preview'].update(
        status='full_candidate_preview_completed_not_a_formal_backtest',
        signal_dates_completed=[row['signal_date'] for row in coverage['weekly']],
        recorded_stock_weeks=coverage['recorded_stock_weeks'],
        valid_predictions=coverage['status_counts'].get('preview_ok', 0),
        unavailable_predictions=coverage['status_counts'].get('query_unavailable', 0),
        insufficient_match_predictions=coverage['status_counts'].get('insufficient_eligible_matches', 0),
        full_candidate_continuous_preview_completed=True,
        continuous_preview_signal_start=provenance['start'], continuous_preview_signal_end=provenance['end'],
        continuous_preview_daily_sessions=len(result['runs'][0]['result']['daily']),
        full_prediction_integrity_passed=True,
        continuous_preview_formal_acceptance=False)
    (root / 'research/stage17/research_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Verified-membership preview; formal execution pending: {report}', flush=True)


if __name__ == '__main__':
    main()
