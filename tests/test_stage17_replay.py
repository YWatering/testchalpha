"""Synthetic account replay checks, not historical strategy acceptance."""

import copy
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from kline_retrieval.stage15_portfolio import CostConfig, RawBar
from kline_retrieval.stage15_weekly import WeeklySchedule
from kline_retrieval.stage17_replay import (
    continuous_preview, daily_account_path, prepare_signals, reconcile_account, write_outputs,
)
from kline_retrieval.stage17_batch import BatchJournal
from kline_retrieval.stage17_full_report import (
    annual_returns, prediction_diagnostics, simulate_etf_control, verify_complete_journal,
    weekly_threshold_selection_counts, write_complete_report,
)

FIRST, SECOND = date(2024, 1, 5), date(2024, 1, 12)
ENTRY, NEXT_ENTRY, END = date(2024, 1, 8), date(2024, 1, 15), date(2024, 1, 19)
SCHEDULE = (WeeklySchedule(1, 2024, 1, FIRST, ENTRY, SECOND),
            WeeklySchedule(2, 2024, 2, SECOND, NEXT_ENTRY, END))


def fixture():
    rows, members = {}, {}
    for week in SCHEDULE:
        rows[week.signal_date] = []
        members[week.signal_date] = []
        for symbol in ('000001', '000002'):
            rows[week.signal_date].append({
                'symbol': symbol, 'status': 'preview_ok', 'result': {
                    'query': {'symbol': symbol, 'date': str(week.signal_date)},
                    'research': {'formal_backtest_allowed': False, 'eligible_for_entry': True,
                                 'entry_qualification': 'eligible'},
                    'statistics': {'5': {'weighted_mean': .02 if symbol == '000001' else -.02}}}})
            members[week.signal_date].append({'symbol': symbol, 'entry_date': str(week.entry_date),
                                             'eligible_for_entry': 'True'})
    bars = {(symbol, session): RawBar(symbol, session, price, price, price, price, price)
            for symbol in ('000001', '000002') for session, price in (
                (FIRST, 10), (ENTRY, 10), (SECOND, 11), (NEXT_ENTRY, 11), (END, 11))}
    return rows, members, bars


class Stage17ReplayTests(unittest.TestCase):
    def test_natural_year_returns_link_prior_close_instead_of_resetting_capital(self):
        records = annual_returns({'parameters': {'initial_capital': 1_000_000}, 'daily': [
            {'date': '2024-12-30', 'equity': 1_100_000}, {'date': '2024-12-31', 'equity': 1_200_000},
            {'date': '2025-01-02', 'equity': 1_080_000}, {'date': '2025-12-31', 'equity': 1_320_000}]})
        self.assertAlmostEqual(records[0]['net_return'], .2)
        self.assertAlmostEqual(records[1]['net_return'], .1)
        self.assertAlmostEqual((1 + records[0]['net_return']) * (1 + records[1]['net_return']), 1.32)

    def replay(self, rows, members, bars, **kwargs):
        return continuous_preview(rows, members, SCHEDULE, bars,
                                  {'000001': 'MAIN', '000002': 'MAIN'},
                                  (FIRST, ENTRY, SECOND, NEXT_ENTRY, END),
                                  thresholds=[.01, .05], total_weights=[1, .9],
                                  expected_members=2, **kwargs)

    def test_account_carries_forward_and_caps_do_not_force_all_in(self):
        rows, members, bars = fixture()
        result = self.replay(rows, members, bars, costs=CostConfig(0, 0, 0, 0, 100))
        self.assertEqual(len(result['runs']), 6)
        strategy = result['runs'][1]['result']
        first, second = strategy['weekly']
        self.assertEqual(first['end_value'], 1_010_000)
        self.assertEqual(second['start_value'], first['end_value'])
        self.assertEqual(first['target_total_weight'], .1)
        self.assertEqual(first['cash_end'], 900_000)
        self.assertEqual(second['cash_end'], 909_900)
        self.assertGreater(strategy['metrics']['max_daily_position_weight'], .1)
        self.assertLess(strategy['metrics']['max_daily_total_stock_weight'], .11)
        self.assertTrue(all(item['passed'] for run in result['runs'] for item in run['accounting_audit']))
        self.assertFalse(result['formal_backtest_performed'])
        self.assertFalse(result['threshold_selection_performed'])

    def test_missing_prediction_does_not_remove_member_from_benchmark(self):
        rows, members, bars = fixture()
        rows[FIRST][1] = {'symbol': '000002', 'status': 'query_unavailable', 'reason': 'synthetic history missing'}
        predictions, benchmark, coverage = prepare_signals(rows, members, SCHEDULE, expected_members=2)
        self.assertEqual(len(predictions[FIRST]), 1)
        self.assertEqual(len(benchmark[FIRST]), 2)
        self.assertEqual(len(coverage), 4)
        self.assertEqual(coverage[1]['reason'], 'query_unavailable')
        result = self.replay(rows, members, bars)
        self.assertEqual(result['runs'][0]['result']['weekly'][0]['selected_count'], 2)

    def test_completely_missing_member_has_no_invented_price_or_fill(self):
        rows, members, bars = fixture()
        for day in rows:
            rows[day][1] = {'symbol': '000002', 'status': 'query_unavailable', 'reason': 'no history'}
        bars = {key: bar for key, bar in bars.items() if key[0] != '000002'}
        result = continuous_preview(rows, members, SCHEDULE, bars, {'000001': 'MAIN'},
                                    (FIRST, ENTRY, SECOND, NEXT_ENTRY, END), thresholds=[.01],
                                    total_weights=[1], expected_members=2)
        baseline = result['runs'][0]['result']
        self.assertEqual(baseline['weekly'][0]['selected_count'], 2)
        self.assertTrue(any(trade.symbol == '000002' and trade.reason == 'missing_entry_bar'
                            for trade in baseline['trades']))
        self.assertFalse(any(trade.symbol == '000002' and trade.price is not None
                             for trade in baseline['trades']))

    def test_known_removal_excludes_both_signal_and_benchmark(self):
        rows, members, bars = fixture()
        members[FIRST][0]['eligible_for_entry'] = 'False'
        rows[FIRST][0]['result']['research'].update(eligible_for_entry=False, entry_qualification='known_removal')
        predictions, benchmark, coverage = prepare_signals(rows, members, SCHEDULE, expected_members=2)
        self.assertEqual(predictions[FIRST][0]['symbol'], '000002')
        self.assertEqual([row['symbol'] for row in benchmark[FIRST]], ['000002'])
        self.assertEqual(coverage[0]['reason'], 'known_removal_before_entry')

    def test_all_unavailable_week_remains_and_liquidates_old_holding(self):
        rows, members, bars = fixture()
        rows[SECOND] = [{'symbol': symbol, 'status': 'query_unavailable', 'reason': 'synthetic'}
                        for symbol in ('000001', '000002')]
        result = self.replay(rows, members, bars, costs=CostConfig(0, 0, 0, 0, 100))
        first, second = result['runs'][1]['result']['weekly']
        self.assertEqual(second['selected_count'], 0)
        self.assertEqual(second['holding_count'], 0)
        self.assertEqual(second['cash_end'], first['end_value'])

    def test_incomplete_duplicate_or_wrong_membership_is_rejected(self):
        rows, members, bars = fixture()
        cases = []
        wrong = copy.deepcopy(rows)
        del wrong[SECOND]
        cases.append((wrong, members))
        wrong = copy.deepcopy(rows)
        wrong[FIRST].pop()
        cases.append((wrong, members))
        wrong = copy.deepcopy(rows)
        wrong[FIRST][1] = wrong[FIRST][0]
        cases.append((wrong, members))
        wrong = copy.deepcopy(members)
        wrong[FIRST][1]['symbol'] = '000003'
        cases.append((rows, wrong))
        for signals, pool in cases:
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                self.replay(signals, pool, bars)

    def test_pending_calendar_or_conflicting_website_eligibility_rejected(self):
        rows, members, _ = fixture()
        for field, value in (('entry_date', '2024-01-09'), ('eligible_for_entry', ''),
                             ('eligible_for_entry', 'False')):
            wrong = copy.deepcopy(members)
            wrong[FIRST][0][field] = value
            with self.assertRaises(ValueError):
                prepare_signals(rows, wrong, SCHEDULE, expected_members=2)
        wrong = copy.deepcopy(rows)
        wrong[FIRST][0]['result']['query']['date'] = str(SECOND)
        with self.assertRaises(ValueError):
            prepare_signals(wrong, members, SCHEDULE, expected_members=2)

    def test_account_audit_detects_cash_nav_quantity_and_continuity_corruption(self):
        rows, members, bars = fixture()
        result = self.replay(rows, members, bars)['runs'][1]['result']
        for field in ('cash_end', 'end_value', 'start_value', 'net_return'):
            wrong = copy.deepcopy(result)
            wrong['weekly'][0][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                reconcile_account(wrong, bars)
        wrong = copy.deepcopy(result)
        wrong['positions'][0]['post_trade_quantity'] += 100
        with self.assertRaises(ValueError):
            reconcile_account(wrong, bars)

    def test_slippage_is_embedded_in_fills_and_not_double_counted(self):
        rows, members, bars = fixture()
        run = self.replay(rows, members, bars)['runs'][1]
        account = run['result']
        first = account['weekly'][0]
        fills = [trade for trade in account['trades'] if trade.signal_date == FIRST and trade.price is not None]
        expected_cash = 1_000_000 - sum(trade.notional + trade.commission for trade in fills)
        self.assertAlmostEqual(first['cash_end'], expected_cash)
        self.assertGreater(sum(trade.slippage for trade in fills), 0)
        self.assertAlmostEqual(first['transaction_cost'], sum(trade.commission + trade.slippage for trade in fills))

    def test_report_keeps_preview_status_and_dynamic_threshold_labels(self):
        rows, members, bars = fixture()
        result = self.replay(rows, members, bars)
        provenance = {'start': str(FIRST), 'end': str(SECOND), 'valuation_end': str(END),
                      'inactive_raw_rows_excluded': 0, 'identity': {'index_version': 'synthetic-only'},
                      'selected_payloads_sha256': 'synthetic-not-research'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'research/stage17').mkdir(parents=True)
            report = write_outputs(root, result, provenance)
            text = report.read_text(encoding='utf-8')
            self.assertIn('不是正式研究结论', text)
            self.assertIn('| 信号日 | 同池等权 | 1.0% | 5.0% |', text)
            self.assertNotIn('| 0.5% |', text)
            self.assertIn('平均期末现金比例', text)
            self.assertIn('日度收盘最大回撤', text)
            self.assertIn('最大单股实际占比', text)
            self.assertTrue((root / 'data/processed/stage17/continuous-preview-2024-01-05_2024-01-12/summary.json').is_file())
            self.assertTrue((root / 'data/processed/stage17/continuous-preview-2024-01-05_2024-01-12/colproj-t0.01-g1-daily.csv').is_file())

    def test_later_valuation_price_does_not_change_earlier_nav(self):
        rows, members, bars = fixture()
        original = self.replay(rows, members, bars)['runs'][1]['result']['weekly'][0]
        for symbol in ('000001', '000002'):
            bars[(symbol, END)] = RawBar(symbol, END, 100, 100, 100, 100, 11)
        changed = self.replay(rows, members, bars)['runs'][1]['result']['weekly'][0]
        self.assertEqual(original, changed)

    def test_daily_drawdown_captures_loss_hidden_by_week_end_recovery(self):
        rows, members, bars = fixture()
        middle = date(2024, 1, 10)
        bars[('000001', middle)] = RawBar('000001', middle, 5, 5, 5, 5, 10)
        result = continuous_preview(
            rows, members, SCHEDULE, bars, {'000001': 'MAIN', '000002': 'MAIN'},
            (FIRST, ENTRY, middle, SECOND, NEXT_ENTRY, END),
            thresholds=[.01], total_weights=[1], expected_members=2,
            costs=CostConfig(0, 0, 0, 0, 100))['runs'][1]['result']
        daily = {row['date']: row for row in result['daily']}
        self.assertEqual(daily[str(middle)]['equity'], 950_000)
        self.assertAlmostEqual(result['metrics']['daily_max_drawdown'], -.05)
        self.assertEqual(daily[str(SECOND)]['equity'], result['weekly'][0]['end_value'])
        self.assertEqual(daily[str(END)]['cash'], result['weekly'][-1]['cash_end'])

    def test_missing_daily_bar_uses_only_previous_mark_and_counts_staleness(self):
        rows, members, bars = fixture()
        account = self.replay(rows, members, bars)['runs'][1]['result']
        missing_day = date(2024, 1, 9)
        calendar = (FIRST, ENTRY, missing_day, SECOND, NEXT_ENTRY, END)
        original, _ = daily_account_path(account, bars, calendar)
        observed = {row['date']: row for row in original}
        self.assertEqual(observed[str(missing_day)]['stale_mark_count'], 1)
        self.assertEqual(observed[str(missing_day)]['equity'], observed[str(ENTRY)]['equity'])
        self.assertAlmostEqual(observed[str(missing_day)]['total_stock_weight'],
                               observed[str(missing_day)]['stock_value'] / observed[str(missing_day)]['equity'])
        later = date(2024, 1, 10)
        bars[('000001', later)] = RawBar('000001', later, 99, 99, 99, 99, 10)
        changed, _ = daily_account_path(account, bars, calendar)
        self.assertEqual(original[:3], changed[:3])

    def test_daily_calendar_must_cover_fills_and_weekly_marks(self):
        rows, members, bars = fixture()
        account = self.replay(rows, members, bars)['runs'][1]['result']
        calendar = (FIRST, ENTRY, SECOND, NEXT_ENTRY, END)
        for missing in (FIRST, ENTRY, SECOND, NEXT_ENTRY, END):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                daily_account_path(account, bars, [day for day in calendar if day != missing])
        wrong = copy.deepcopy(account)
        wrong['weekly'][0]['end_value'] += 1
        with self.assertRaises(ValueError):
            daily_account_path(wrong, bars, calendar)

    def test_full_journal_requires_every_row_and_matching_status(self):
        identity = {'research': {'formal_backtest_allowed': False}, 'parameters': {}, 'index_version': 'synthetic'}
        members = [{'signal_date': str(day), 'symbol': symbol} for day in (FIRST, SECOND)
                   for symbol in ('000001', '000002')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'journal.sqlite3'
            journal = BatchJournal(path, identity)
            for day in (FIRST, SECOND):
                if day == SECOND:
                    with self.assertRaisesRegex(ValueError, 'incomplete'):
                        verify_complete_journal(path, members, identity)
                journal.commit(str(day), ['000001', '000002'], {
                    'status': 'preview_only', 'date': str(day), 'research': identity['research'],
                    'rows': [{'symbol': symbol, 'status': 'query_unavailable',
                              'error_type': 'SyntheticMissing', 'reason': 'synthetic no data'}
                             for symbol in ('000001', '000002')]})
            coverage = verify_complete_journal(path, members, identity)
            self.assertEqual(coverage['recorded_stock_weeks'], 4)
            self.assertEqual(coverage['status_counts'], {'query_unavailable': 4})
            self.assertEqual(len(coverage['weekly']), 2)
            self.assertEqual(len(coverage['unavailable']), 2)
            with sqlite3.connect(path) as connection:
                connection.execute("UPDATE predictions SET status='preview_ok' WHERE symbol='000001'")
            with self.assertRaisesRegex(ValueError, 'status differs'):
                verify_complete_journal(path, members, identity)

    def test_full_report_cannot_promote_source_acceptance_or_pending_outcomes(self):
        rows, members, bars = fixture()
        result = self.replay(rows, members, bars)
        provenance = {'start': str(FIRST), 'end': str(SECOND), 'valuation_end': str(END),
                      'inactive_raw_rows_excluded': 0, 'identity': {'index_version': 'synthetic'},
                      'selected_payloads_sha256': 'synthetic-not-research'}
        coverage = {'signal_week_count': 3, 'recorded_stock_weeks': 6,
                    'status_counts': {'preview_ok': 6}, 'all_payloads_sha256': 'synthetic-only',
                    'weekly': [{'signal_date': str(day), 'member_count': 2, 'preview_ok': 2,
                                'query_unavailable': 0, 'insufficient_eligible_matches': 0}
                               for day in (FIRST, SECOND, END)], 'unavailable': []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'research/stage17').mkdir(parents=True)
            path = write_complete_report(root, result, provenance, coverage, prediction_only_dates=[str(END)])
            manifest = json.loads((root / 'research/stage17/full_preview_manifest.json').read_text())
            self.assertFalse(manifest['formal_stage17_accepted'])
            self.assertFalse(manifest['historical_pool_accepted'])
            self.assertTrue(manifest['full_candidate_prediction_completed'])
            self.assertEqual(manifest['prediction_only_dates'], [str(END)])
            weekly_counts = manifest['weekly_threshold_selection_counts']
            self.assertEqual([row['signal_date'] for row in weekly_counts],
                             [str(FIRST), str(SECOND), str(END)])
            self.assertEqual([item['selected_count'] for item in weekly_counts[0]['counts']], [1, 0])
            self.assertEqual([item['selected_count'] for item in weekly_counts[-1]['counts']], [None, None])
            self.assertEqual({case['selected_count'] for case in manifest['small_selection_cases']}, {0, 1})
            single = next(case for case in manifest['small_selection_cases']
                          if case['selected_count'] == 1 and case['total_weight'] == 1)
            self.assertEqual(single['target_amount'], 100_000)
            self.assertEqual(single['target_cash'], 900_000)
            self.assertIn('入选信号按股票—周计数', path.read_text())
            self.assertIn('## 逐周入选数量说明', path.read_text())
            self.assertIn('阶段十七逐周阈值入选数量明细报告', path.read_text())
            self.assertNotIn(f'| {END} | — | — |', path.read_text())
            self.assertIn(f'仅作预测、未计入已实现收益评价的信号日：{END}', path.read_text())

    def test_weekly_selection_counts_reject_cap_dependent_signal_counts(self):
        rows, members, bars = fixture()
        result = self.replay(rows, members, bars)
        counts = weekly_threshold_selection_counts(result['runs'], [str(END)])
        self.assertEqual(len(counts), 3)
        wrong = copy.deepcopy(result['runs'])
        changed = next(run for run in wrong if run['name'] == 'colproj' and run['total_weight'] == .9)
        changed['result']['weekly'][0]['selected_count'] += 1
        with self.assertRaisesRegex(ValueError, 'differ across'):
            weekly_threshold_selection_counts(wrong, [str(END)])

    def test_prediction_evaluation_never_zero_fills_or_changes_saved_selection(self):
        rows, _, bars = fixture()
        original = copy.deepcopy(rows)
        missing = dict(bars)
        del missing[('000001', END)]
        diagnostics, evaluated = prediction_diagnostics(rows, SCHEDULE, missing, [0, .01, .05])
        self.assertEqual(rows, original)
        self.assertFalse(diagnostics['future_labels_used_for_selection'])
        self.assertEqual(len(evaluated), 3)
        self.assertEqual(diagnostics['missing_counts'], {'realized_label_missing': 1})
        self.assertEqual(diagnostics['thresholds'][1]['stock_weeks'], 1)
        self.assertAlmostEqual(diagnostics['thresholds'][1]['realized_gross_mean'], .1)
        self.assertIsNone(diagnostics['thresholds'][2]['realized_gross_mean'])

    def test_etf_control_holds_one_position_and_requires_complete_marks(self):
        _, _, original = fixture()
        bars = {('510300', day): RawBar('510300', day, bar.open, bar.high, bar.low, bar.close, bar.pre_close)
                for (symbol, day), bar in original.items() if symbol == '000001'}
        calendar = (FIRST, ENTRY, SECOND, NEXT_ENTRY, END)
        control = simulate_etf_control(SCHEDULE, bars, calendar, initial_capital=1_000_000,
                                       costs=CostConfig(0, .1, 0, 0, 100))
        fills = [trade for trade in control['result']['trades'] if trade.price is not None and trade.quantity > 0]
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].action, 'buy')
        self.assertEqual(control['result']['parameters']['costs']['stamp_duty_rate'], 0)
        self.assertEqual(control['result']['parameters']['max_position_weight'], 1)
        self.assertEqual(control['result']['weekly'][-1]['end_value'], 1_100_000)
        self.assertTrue(all(row['passed'] for row in control['accounting_audit']))
        del bars[('510300', SECOND)]
        with self.assertRaisesRegex(ValueError, 'ETF does not cover'):
            simulate_etf_control(SCHEDULE, bars, calendar, initial_capital=1_000_000,
                                 costs=CostConfig(0, 0, 0, 0, 100))

    def test_uncapped_control_has_separate_output_paths(self):
        rows, members, bars = fixture()
        limited = self.replay(rows, members, bars)
        unlimited = self.replay(rows, members, bars, max_position_weight=1)
        provenance = {'start': str(FIRST), 'end': str(SECOND), 'valuation_end': str(END),
                      'inactive_raw_rows_excluded': 0, 'identity': {'index_version': 'synthetic'},
                      'selected_payloads_sha256': 'synthetic-not-research'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'research/stage17').mkdir(parents=True)
            original = write_outputs(root, limited, provenance)
            before = original.read_bytes()
            comparison = write_outputs(root, unlimited, provenance)
            self.assertNotEqual(original, comparison)
            self.assertEqual(original.read_bytes(), before)
            self.assertIn('-p1', comparison.name)


if __name__ == '__main__':
    unittest.main()
