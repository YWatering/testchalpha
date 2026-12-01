"""Continuous-account integration of website previews, never acceptance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from bisect import bisect_right
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .offline_index import CompositeOfflineFeatureIndex
from .stage15_portfolio import CostConfig, load_database_data
from .stage15_weekly import build_weekly_schedule, load_market_dates
from .stage17_allocation import allocation_preview
from .stage17_batch import encoded, validate_row
from .stage17_portfolio import simulate_stage17
from .stage17_prediction import ENGINE, LABEL, readonly


def prepare_signals(rows_by_week, members_by_week, schedule, *, expected_members=300):
    """Keep unavailable members in coverage, not as zero-valued predictions."""
    days = {item.signal_date for item in schedule}
    if (not days or len(days) != len(schedule) or set(rows_by_week) != days
            or set(members_by_week) != days or any(not item.label_complete for item in schedule)):
        raise ValueError("requires every complete week in the selected calendar")
    predictions, benchmark, coverage = {}, {}, []
    for week in schedule:
        day = week.signal_date
        rows, members = rows_by_week[day], members_by_week[day]
        if (len(members) != expected_members or len({item['symbol'] for item in members}) != expected_members
                or {item['symbol'] for item in rows} != {item['symbol'] for item in members}):
            raise ValueError("prediction membership differs from the full weekly pool")
        allocation_preview(rows, thresholds=[0], expected_members=expected_members)
        eligibility = {}
        for member in members:
            if (member['entry_date'] != str(week.entry_date)
                    or member['eligible_for_entry'] not in ('True', 'False')):
                raise ValueError("entry calendar or point-in-time eligibility is unresolved")
            eligibility[member['symbol']] = member['eligible_for_entry'] == 'True'
        predictions[day], benchmark[day] = [], []
        for row in rows:
            symbol, reason = row['symbol'], row['status']
            signal = dict(symbol=symbol, signal_date=day, entry_date=week.entry_date,
                          exit_date=week.exit_date, signal_strength=None)
            if eligibility[symbol]:
                benchmark[day].append({**signal, 'predicted_return': 1.0})
            if 'result' in row:
                result = row['result']
                if (result['query'] != {'symbol': symbol, 'date': str(day)}
                        or result['research']['eligible_for_entry'] is not eligibility[symbol]):
                    raise ValueError("website prediction disagrees with the weekly entry qualification")
                if row['status'] == 'preview_ok' and eligibility[symbol]:
                    predictions[day].append({**signal, 'predicted_return': result['statistics']['5']['weighted_mean']})
                elif not eligibility[symbol]:
                    reason = 'known_removal_before_entry'
            coverage.append({'signal_date': str(day), 'symbol': symbol, 'prediction_status': row['status'],
                             'entry_eligible': eligibility[symbol], 'reason': reason})
    return predictions, benchmark, coverage


def reconcile_account(result, bars):
    """Rebuild cash and quantities from fills; slippage is already in fill prices."""
    cash = result['parameters']['initial_capital']
    quantities, records = {}, []
    history = {}
    for symbol, session in bars:
        history.setdefault(symbol, []).append(session)
    for sessions in history.values():
        sessions.sort()
    previous = cash
    for week in result['weekly']:
        signal, end = week['signal_date'], date.fromisoformat(week['exit_date'])
        for trade in result['trades']:
            if str(trade.signal_date) != signal or trade.price is None or trade.quantity <= 0:
                continue
            if not math.isclose(trade.notional, trade.quantity * trade.price, abs_tol=1e-7):
                raise ValueError('fill notional does not reconcile')
            direction = 1 if trade.action == 'buy' else -1
            quantities[trade.symbol] = quantities.get(trade.symbol, 0) + direction * trade.quantity
            cash -= direction * trade.notional + trade.commission + trade.stamp_duty
            if cash < -1e-6 or quantities[trade.symbol] < 0:
                raise ValueError('cash or holdings became negative')
        value = cash
        for symbol, quantity in quantities.items():
            if quantity <= 0:
                continue
            sessions = history.get(symbol, ())
            position = bisect_right(sessions, end) - 1
            if position < 0:
                raise ValueError('held security has no visible valuation price')
            value += quantity * bars[(symbol, sessions[position])].close
        errors = [abs(cash - week['cash_end']), abs(value - week['end_value']),
                  abs(previous - week['start_value'])]
        if max(errors) > 1e-6 or not math.isclose(week['net_return'], value / previous - 1, abs_tol=1e-12):
            raise ValueError('weekly cash, holdings, NAV or return does not reconcile')
        positions = [row for row in result['positions'] if row['signal_date'] == signal]
        if ({row['symbol']: row['post_trade_quantity'] for row in positions if row['post_trade_quantity']}
                != {symbol: quantity for symbol, quantity in quantities.items() if quantity}):
            raise ValueError('position ledger differs from executed fills')
        records.append({'signal_date': signal, 'cash_error': errors[0], 'nav_error': errors[1],
                        'continuity_error': errors[2], 'passed': True})
        previous = value
    return records


def daily_account_path(result, bars, market_dates):
    """Mark each session using only visible closes and that morning's fills."""
    weeks = result['weekly']
    if not weeks:
        raise ValueError('daily valuation requires a nonempty weekly account')
    start = date.fromisoformat(weeks[0]['signal_date'])
    end = date.fromisoformat(weeks[-1]['exit_date'])
    history, fills = {}, {}
    for symbol, session in bars:
        history.setdefault(symbol, []).append(session)
    for sessions in history.values():
        sessions.sort()
    for trade in result['trades']:
        if trade.price is not None and trade.quantity > 0:
            fills.setdefault(trade.entry_date, []).append(trade)
    cash = previous = peak = float(result['parameters']['initial_capital'])
    quantities, output = {}, []
    drawdown = 0.0
    for day in sorted(set(market_dates)):
        if not start <= day <= end:
            continue
        for trade in fills.get(day, ()):
            direction = 1 if trade.action == 'buy' else -1
            quantities[trade.symbol] = quantities.get(trade.symbol, 0) + direction * trade.quantity
            cash -= direction * trade.notional + trade.commission + trade.stamp_duty
            if quantities[trade.symbol] < 0 or cash < -1e-6:
                raise ValueError('daily account has negative holdings or cash')
        equity, stale, count, largest = cash, 0, 0, 0.0
        for symbol, quantity in quantities.items():
            if quantity <= 0:
                continue
            sessions = history.get(symbol, ())
            position = bisect_right(sessions, day) - 1
            if position < 0:
                raise ValueError('daily holding has no visible close')
            mark_date = sessions[position]
            notional = quantity * bars[(symbol, mark_date)].close
            equity += notional
            largest = max(largest, notional)
            stale += int(mark_date != day)
            count += 1
        if equity <= 0:
            raise ValueError('daily account equity must be positive')
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
        output.append({'date': str(day), 'cash': cash, 'stock_value': equity - cash,
                       'equity': equity, 'net_return': equity / previous - 1,
                       'holding_count': count, 'stale_mark_count': stale,
                       'total_stock_weight': (equity - cash) / equity,
                       'max_position_weight': largest / equity,
                       'drawdown': equity / peak - 1})
        previous = equity
    by_date = {row['date']: row for row in output}
    if (not output or output[0]['date'] != str(start) or output[-1]['date'] != str(end)
            or any(day not in set(market_dates) for day in fills)):
        raise ValueError('daily calendar cannot cover the complete execution interval')
    for week in weeks:
        observed = by_date.get(week['exit_date'])
        if (observed is None or abs(observed['equity'] - week['end_value']) > 1e-6
                or abs(observed['cash'] - week['cash_end']) > 1e-6):
            raise ValueError('daily and weekly account marks disagree')
    return output, drawdown


def audit_daily_account(result, bars, market_dates):
    daily, drawdown = daily_account_path(result, bars, market_dates)
    result['daily'] = daily
    result['metrics'].update(
        daily_max_drawdown=drawdown,
        max_daily_position_weight=max(row['max_position_weight'] for row in daily),
        max_daily_total_stock_weight=max(row['total_stock_weight'] for row in daily),
        stale_mark_session_count=sum(row['stale_mark_count'] > 0 for row in daily))
    return reconcile_account(result, bars)


def continuous_preview(rows_by_week, members_by_week, schedule, bars, boards, market_dates,
                       *, thresholds, total_weights, initial_capital=1_000_000,
                       max_position_weight=.1, costs=CostConfig(), expected_members=300):
    if (not thresholds or len(set(thresholds)) != len(thresholds)
            or any(not math.isfinite(value) for value in thresholds)
            or not total_weights or len(set(total_weights)) != len(total_weights)):
        raise ValueError('finite distinct thresholds and distinct exposure caps are required')
    predictions, benchmark, coverage = prepare_signals(
        rows_by_week, members_by_week, schedule, expected_members=expected_members)
    runs = []
    for cap in total_weights:
        for name, signals, threshold in [('member_equal_weight', benchmark, 0),
                                         *[('colproj', predictions, value) for value in thresholds]]:
            result = simulate_stage17(
                signals, schedule, bars, boards, market_dates, threshold=threshold,
                initial_capital=initial_capital, max_position_weight=max_position_weight,
                max_total_weight=cap, costs=costs)
            if len(result['weekly']) != len(schedule):
                raise ValueError('simulation silently omitted a calendar week')
            runs.append({'name': name, 'threshold': threshold if name == 'colproj' else None,
                         'total_weight': cap, 'result': result,
                         'accounting_audit': audit_daily_account(result, bars, market_dates)})
    return {'format': 'stage17-continuous-replay-preview-v1', 'status': 'preview_only',
            'formal_backtest_performed': False, 'preview_returns_generated': True,
            'historical_pool_accepted': False, 'threshold_selection_performed': False,
            'coverage': coverage, 'runs': runs}


def load_inputs(root, journal_path, start, end):
    contract = json.loads((root / 'research/stage17/input_contract.json').read_text())
    audit = json.loads((root / 'research/stage17/candidate_membership_audit.json').read_text())
    pool_path = (root / audit['weekly_pool_file']).resolve()
    if (not pool_path.is_relative_to(root / 'data/processed/stage17')
            or audit.get('historical_pool_accepted') is not False
            or hashlib.sha256(pool_path.read_bytes()).hexdigest() != audit['weekly_pool_sha256']):
        raise ValueError('candidate membership changed or is not a preview')
    database = root / contract['database']
    with readonly(database) as connection:
        metadata = dict(connection.execute('SELECT key,value FROM dataset_meta'))
        if (metadata.get('source_hash') != contract['raw_source_hash']
                or metadata.get('reconstructed_source_hash') != contract['reconstructed_source_hash']
                or metadata.get('price_basis') != contract['price_basis']
                or audit['raw_source_hash'] != contract['raw_source_hash']
                or audit['reconstructed_source_hash'] != contract['reconstructed_source_hash']):
            raise ValueError('latest raw/reconstructed market versions changed')
        calendar = build_weekly_schedule(load_market_dates(connection), start_date=start, end_date=end)
    if (not calendar or calendar[0].signal_date != start or calendar[-1].signal_date != end
            or any(not week.label_complete for week in calendar)):
        raise ValueError('endpoints must be signal days with complete labels; no missing weeks may be skipped')
    days = {week.signal_date for week in calendar}
    members = {day: [] for day in days}
    with pool_path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            day = date.fromisoformat(row['signal_date'])
            if day in days:
                if row['membership_status'] != 'reverse_derived_candidate_not_accepted':
                    raise ValueError('membership is not marked as an unaccepted candidate')
                members[day].append(row)
    manifest_path = root / contract['index_manifests']['colproj']
    manifest = json.loads(manifest_path.read_text())
    index = CompositeOfflineFeatureIndex([manifest_path.parent / item for item in manifest['indexes']])
    with readonly(journal_path) as connection:
        identity = json.loads(connection.execute("SELECT value FROM run_meta WHERE key='identity'").fetchone()[0])
        required = {'historical_pool_accepted': False, 'formal_backtest_allowed': False,
                    'source_hash': contract['reconstructed_source_hash'], 'raw_source_hash': contract['raw_source_hash'],
                    'membership_sha256': audit['weekly_pool_sha256'], 'retrieval_engine': ENGINE, 'prediction_label': LABEL}
        if (identity['format'] != 'stage17-preview-batch-v1'
                or any(identity['research'].get(key) != value for key, value in required.items())
                or identity['index_version'] != index.version_id or index.source_hash != required['source_hash']
                or identity['parameters'].get('model') != 'colproj'):
            raise ValueError('journal does not match current website ColProj input versions')
        rows = {day: [] for day in days}
        digests = []
        for day, symbol, payload, digest in connection.execute(
                'SELECT signal_date,symbol,payload,payload_sha256 FROM predictions WHERE signal_date BETWEEN ? AND ? '
                'ORDER BY signal_date,symbol', (str(start), str(end))):
            if date.fromisoformat(day) not in days or hashlib.sha256(payload.encode()).hexdigest() != digest:
                raise ValueError('journal date or payload hash mismatch')
            row = json.loads(payload)
            validate_row(row, symbol, day, identity)
            rows[date.fromisoformat(day)].append(row)
            digests.append([day, symbol, digest])
    symbols = sorted({item['symbol'] for group in members.values() for item in group})
    end_date = max(week.exit_date for week in calendar)
    bars, boards, market_dates = load_database_data(database, symbols, str(start), str(end_date))
    if any(boards.get(symbol) not in {'MAIN', 'CHINEXT', 'STAR', 'BSE'} for symbol in {key[0] for key in bars}):
        raise ValueError('board classification missing; cannot infer opening limits')
    placeholders = ','.join('?' for _ in symbols)
    with readonly(database) as connection:
        inactive = {(symbol, date.fromisoformat(day)) for symbol, day in connection.execute(
            f'SELECT symbol,date FROM daily_bars WHERE symbol IN ({placeholders}) AND date BETWEEN ? AND ? '
            'AND (amount IS NULL OR amount<=0 OR volume IS NULL OR volume<=0)', (*symbols, str(start), str(end_date)))}
    for key in inactive:
        bars.pop(key, None)
    for bar in bars.values():
        prices = (bar.open, bar.high, bar.low, bar.close)
        if (any(not math.isfinite(value) or value <= 0 for value in prices)
                or bar.pre_close is None or not math.isfinite(bar.pre_close) or bar.pre_close <= 0
                or not bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high):
            raise ValueError(f'invalid raw OHLC/pre-close: {bar.symbol} {bar.session}')
    provenance = {'identity': identity, 'journal': str(journal_path.relative_to(root)),
                  'selected_payloads_sha256': hashlib.sha256(encoded(digests).encode()).hexdigest(),
                  'start': str(start), 'end': str(end), 'valuation_end': str(end_date),
                  'inactive_raw_rows_excluded': len(inactive), 'raw_bars_loaded': len(bars)}
    return rows, members, calendar, bars, boards, market_dates, provenance


def write_outputs(root, result, provenance):
    suffix = f"{provenance['start']}_{provenance['end']}"
    position_cap = result['runs'][0]['result']['parameters']['max_position_weight']
    if position_cap != .1:
        suffix += f'-p{position_cap:g}'
    folder = root / 'data/processed/stage17' / f'continuous-preview-{suffix}'
    folder.mkdir(parents=True, exist_ok=True)
    summaries = []
    for run in result['runs']:
        name = f"{run['name']}-t{run['threshold'] if run['threshold'] is not None else 'all'}-g{run['total_weight']:g}"
        account = run['result']
        for category in ('weekly', 'daily', 'trades', 'positions'):
            records = [asdict(item) if category == 'trades' else item for item in account[category]]
            if records:
                with (folder / f'{name}-{category}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
        summaries.append({key: value for key, value in run.items() if key != 'result'} | {
            'metrics': account['metrics'], 'parameters': account['parameters'], 'weekly': account['weekly']})
    with (folder / 'coverage.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result['coverage'][0]))
        writer.writeheader()
        writer.writerows(result['coverage'])
    summary = {key: value for key, value in result.items() if key not in {'runs', 'coverage'}}
    summary.update(provenance=provenance, recorded_stock_weeks=len(result['coverage']),
                   prediction_status_counts=dict(Counter(row['prediction_status'] for row in result['coverage'])),
                   runs=summaries, local_ledgers=str(folder.relative_to(root)))
    (folder / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    parameters = summaries[0]['parameters']
    costs = parameters['costs']
    thresholds = [run['threshold'] for run in summaries
                  if run['name'] == 'colproj' and run['total_weight'] == summaries[0]['total_weight']]
    report = ['# 阶段十七连续账户联调预览', '',
              '**候选历史池未独立验收；以下只是指定区间的连续账户模拟，不是正式研究结论，也不是投资建议。**', '',
              f"信号区间：{provenance['start']}至{provenance['end']}；期末估值：{provenance['valuation_end']}。",
              f"共{len(summaries[0]['weekly'])}周、{summary['recorded_stock_weeks']}个股票—周，预测状态：{summary['prediction_status_counts']}。", '',
              '## 方法与约束', '',
              '- 只读取阶段16最新库和网站共享服务已保存的ColProj预测，不重新拟合或另造预测。',
              f"- 起始现金{parameters['initial_capital']:,.2f}元，单股目标上限{parameters['max_position_weight']:.0%}；各阈值使用相同预测。",
              '- 周信号在下一交易日原始开盘调仓，原始收盘估值；上一周持仓和现金逐周延续，不每周重置100万元。',
              '- 同池等权基准持有当周全部有入场资格的候选成员，不因预测缺失删除成员；不是沪深300官方指数或ETF收益。',
              f"- 佣金率{costs['commission_rate']:.3%}、最低{costs['minimum_commission']:g}元，买卖各{costs['slippage_rate']:.3%}滑点，"
              f"卖出印花税率{costs['stamp_duty_rate']:.3%}；滑点已计入成交价格，现金不重复扣除。",
              f"- 统一按{costs['lot_size']}股整手，先卖后买；少量达标留现金，买入失败不追加分配给其他股票，无法卖出的旧持仓占用组合预算。",
              '- 涨跌停仅按开盘、昨收和板块比例近似判断，不用当日高低收判断开盘成交。',
              '- 固定5日标签只用于预测；账户按下一信号日收盘估值，末周按第5交易日收盘估值，避免节假日区间重叠。', '',
              '## 阈值与同池基准对照', '',
              '| 总目标上限 | 策略/阈值 | 期末资产（元） | 区间净收益 | 相对同池基准（百分点） | 日度收盘最大回撤 | 总成本（元） | 成交/受阻笔数 |',
              '| --- | --- | --- | --- | --- | --- | --- | --- |']
    benchmarks = {run['total_weight']: run['metrics']['cumulative_return'] for run in summaries
                  if run['name'] == 'member_equal_weight'}
    for run in summaries:
        metric = run['metrics']
        label = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        excess = 100 * (metric['cumulative_return'] - benchmarks[run['total_weight']])
        report.append(f"| {run['total_weight']:.0%} | {label} | {metric['final_value']:,.2f} | "
                      f"{metric['cumulative_return']:.3%} | {excess:+.3f} | {metric['daily_max_drawdown']:.3%} | "
                      f"{metric['total_transaction_cost']:,.2f} | {metric['executed_trade_count']}/{metric['blocked_trade_count']} |")
    for cap in benchmarks:
        group = [run for run in summaries if run['total_weight'] == cap]
        labels = ' | '.join(f'{value:.1%}' for value in thresholds)
        report.extend(['', f'## 逐周净收益（总目标上限{cap:.0%}）', '',
                       f'| 信号日 | 同池等权 | {labels} |',
                       '| ' + ' | '.join(['---'] * (2 + len(thresholds))) + ' |'])
        for position, week in enumerate(group[0]['weekly']):
            values = ' | '.join(f"{run['weekly'][position]['net_return']:.3%}" for run in group)
            report.append(f"| {week['signal_date']} | {values} |")
    report.extend(['', '## 持仓与现金', '',
                   '| 总目标上限 | 策略/阈值 | 平均实际持仓只数 | 平均期末现金比例 | 期末现金（元） |',
                   '| --- | --- | --- | --- | --- |'])
    for run in summaries:
        metric = run['metrics']
        label = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        report.append(f"| {run['total_weight']:.0%} | {label} | {metric['average_holding_count']:.2f} | "
                      f"{metric['average_cash_ratio']:.2%} | {run['weekly'][-1]['cash_end']:,.2f} |")
    report.extend(['', '## 日度实际仓位检查', '',
                   '以下占比以各交易日收盘净资产为分母，不是调仓目标；只覆盖收盘快照，不代表盘中上限。', '',
                   '| 总目标上限 | 策略/阈值 | 最大单股实际占比 | 最大股票总占比 | 含陈旧估值的交易日数 |',
                   '| --- | --- | --- | --- | --- |'])
    for run in summaries:
        metric = run['metrics']
        label = '同池等权' if run['threshold'] is None else f"ColProj ≥ {run['threshold']:.1%}"
        report.append(f"| {run['total_weight']:.0%} | {label} | {metric['max_daily_position_weight']:.2%} | "
                      f"{metric['max_daily_total_stock_weight']:.2%} | {metric['stale_mark_session_count']} |")
    max_error = max(max(item['cash_error'], item['nav_error'], item['continuity_error'])
                    for run in summaries for item in run['accounting_audit'])
    audit = {'format': 'stage17-continuous-replay-audit-v1', 'status': 'preview_only',
             'historical_pool_accepted': False, 'formal_backtest_performed': False,
             'preview_returns_generated': True, 'threshold_selection_performed': False,
             'provenance': provenance, 'recorded_stock_weeks': summary['recorded_stock_weeks'],
             'prediction_status_counts': summary['prediction_status_counts'],
             'week_count': len(summaries[0]['weekly']), 'account_run_count': len(summaries),
             'account_week_checks': sum(len(run['accounting_audit']) for run in summaries),
             'daily_weekly_nav_parity_passed': True,
             'daily_sessions_per_account': len(result['runs'][0]['result']['daily']),
             'maximum_account_error_yuan': max_error, 'all_account_checks_passed': True,
             'local_ledgers': str(folder.relative_to(root))}
    (root / 'research/stage17' / f'continuous_replay_audit-{suffix}.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report.extend(['', '## 对账与限制', '',
                   f'- 已从成交明细独立重算现金、持仓数量、净值、周收益和跨周连续性，最大金额误差{max_error:.10f}元。',
                   f"- 无成交额/成交量的原始记录排除{provenance['inactive_raw_rows_excluded']}条；缺失成交日不成交，估值使用截至当时最后可见有效收盘。",
                   '- 历史池为公告反推候选，独立起点和调整完整性尚未验收；ST筛选、历史交易状态、公司行为及分红总回报仍有限制。',
                   '- 原始股数尚未处理送转及现金分红；这里只是价格收益与账户链路调试，不据此选择阈值、宣称样本外有效或推荐买入。',
                   '- 同池等权是目标规则而非保证所有成员均成交；整手门槛、开盘限制和费用可导致持仓不足300只、残留现金及偏离等权，实际覆盖见持仓表。',
                   '- 单股及组合上限约束调仓目标；价格漂移或旧持仓无法卖出时，实际权重可能偏离，不宣称始终严格满足目标上限。',
                   '- 最大回撤按逐交易日收盘净值计算，并与每周期末账户对账；不是盘中最大回撤。缺失行情沿用最后可见有效收盘，逐日记录陈旧估值数量。',
                   '- 仅报告实际计算的信号区间，不将短区间结果外推为长期年化收益。',
                   '- 期末按持仓估值，不额外假定清仓；交易限制是日线近似，不能代替逐笔撮合；100股规则不覆盖所有板块的特殊申报要求。',
                   '- 正式阶段17仍需完成历史池、公司行为及成交约束复核；全量计算状态须另按完整研究日历和全部预测记录核验，不能仅根据本报告有收益就认定完成。', '',
                   '## 追溯', '',
                   f"- 输入预测版本：`{provenance['identity']['index_version']}`。",
                   f"- 本次预测记录内容哈希：`{provenance['selected_payloads_sha256']}`。",
                   f"- 逐日/逐周账户、逐笔成交、持仓、覆盖表及summary.json保存在 `{folder.relative_to(root)}`。", ''])
    target = root / 'research/stage17' / f'连续账户联调预览-{suffix}.md'
    target.write_text('\n'.join(report), encoding='utf-8')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', required=True, type=date.fromisoformat)
    parser.add_argument('--end', required=True, type=date.fromisoformat)
    parser.add_argument('--journal', type=Path, default=Path('data/processed/stage17/colproj-preview-batch.sqlite3'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    path = (root / args.journal).resolve()
    if not path.is_relative_to(root / 'data/processed/stage17') or not path.is_file() or args.start > args.end:
        parser.error('requires an existing local preview journal and ordered signal dates')
    rows, members, calendar, bars, boards, dates, provenance = load_inputs(root, path, args.start, args.end)
    config = json.loads((root / 'research/stage17/research_config.json').read_text())
    if config.get('models') != ['colproj']:
        raise ValueError('this preview is limited to the active ColProj-only research scope')
    result = continuous_preview(
        rows, members, calendar, bars, boards, dates, thresholds=config['threshold_grid'],
        total_weights=[config['max_total_weight'], config['optional_total_weight_comparison']],
        initial_capital=config['initial_capital'], max_position_weight=config['max_position_weight'],
        costs=CostConfig(**config['costs']))
    print(f'Continuous account preview: {write_outputs(root, result, provenance)}', flush=True)


if __name__ == '__main__':
    main()
