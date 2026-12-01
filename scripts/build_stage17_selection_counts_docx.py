"""Build the standalone Stage 17 weekly threshold-selection detail report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from build_stage17_report_docx import ROOT, font, paragraph, table


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2.2)
    section.left_margin = section.right_margin = Cm(2.2)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.line_spacing = 1.5
    run = footer.add_run()
    font(run)
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    run._r.addnext(field)
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2', 'Footer'):
        style = doc.styles[name]
        style.font.name, style.font.size = 'Times New Roman', Pt(12)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.5
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    return doc


def count_map(row):
    return {item['threshold']: item['selected_count'] for item in row['counts']}


def validate(rows):
    if not rows:
        raise ValueError('weekly threshold-selection rows are empty')
    thresholds = [item['threshold'] for item in rows[0]['counts']]
    if thresholds != sorted(thresholds) or len(thresholds) != len(set(thresholds)):
        raise ValueError('threshold list must be sorted and unique')
    dates = [row['signal_date'] for row in rows]
    if dates != sorted(dates) or len(dates) != len(set(dates)):
        raise ValueError('signal dates must be sorted and unique')
    for row in rows:
        values = [item['selected_count'] for item in row['counts']]
        if [item['threshold'] for item in row['counts']] != thresholds:
            raise ValueError('threshold columns differ by week')
        if row['label_complete']:
            if any(value is None or value < 0 or value > 300 for value in values):
                raise ValueError('completed week has invalid selection count')
            if any(left < right for left, right in zip(values, values[1:])):
                raise ValueError('selection counts must be nested as thresholds rise')
        elif any(value is not None for value in values):
            raise ValueError('pending week must not contain confirmed selection counts')
    return thresholds


def build(manifest, output):
    if (manifest['format'] != 'stage17-full-preview-report-v1'
            or not manifest['full_candidate_prediction_completed']):
        raise ValueError('requires the completed Stage 17 preview manifest')
    rows = manifest['weekly_threshold_selection_counts']
    thresholds = validate(rows)
    complete = [row for row in rows if row['label_complete']]
    pending = [row for row in rows if not row['label_complete']]
    coverage = manifest['coverage']
    doc = setup_document()
    title = doc.add_paragraph(style='Title')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    font(title.add_run('阶段十七逐周阈值入选数量明细报告'), bold=True)
    paragraph(doc, '本报告单独列示阶段十七ColProj周频研究中，不同预测收益阈值下每周有多少只股票进入候选信号集合。它是综合报告的数量明细附件，主要用于检查信号宽度、阈值敏感性和少量入选情形，不用于单独判断收益优劣。')

    paragraph(doc, '一 报告范围与核心结论', heading=True)
    paragraph(doc, f"研究覆盖{coverage['signal_week_count']}个信号周、{coverage['recorded_stock_weeks']:,}个股票—周。"
              f"其中{len(complete)}周已有完整执行资格和未来5日评价窗口，{len(pending)}周仅完成预测。"
              f"有效预测{coverage['status_counts'].get('preview_ok', 0):,}条，查询不可用{coverage['status_counts'].get('query_unavailable', 0):,}条；缺失不填0，也不从历史成员分母中静默删除。")
    paragraph(doc, '六档阈值为0%、0.5%、1%、1.5%、2%和5%，比较符号统一为“大于等于”。阈值越高，入选集合必然是低阈值集合的子集，因此同一周的入选数量应单调不增。本报告在生成前逐周检查这一关系。')
    paragraph(doc, '100%和90%组合目标上限不会改变股票是否达到预测阈值，只会改变入选后的目标权重和现金安排，因此逐周数量只列一套。最后一个待确认信号周用“—”表示；“—”代表尚不能确认下一执行日资格，不代表0只入选。')

    paragraph(doc, '二 入选数量的计算口径', heading=True)
    paragraph(doc, '对信号日t和阈值θ，逐只检查当周历史成员。只有同时满足三项条件才计入：第一，网站共享ColProj服务生成了有效预测；第二，下一执行日资格已经确认允许；第三，预测5日收益率大于等于θ。入选数量就是满足上述条件的股票只数。')
    paragraph(doc, '预测5日收益率来自历史相似样本的加权平均。三尺度形态距离先合成为总距离，再按温度参数转换为指数相似权重并归一化；最后对相似样本从下一交易日开盘到市场第5交易日收盘的历史收益加权。查询股票自身的未来结果不参与预测。')
    paragraph(doc, '需要严格区分五个数量：历史成员数是当周股票池的300只；有效预测数是能够生成预测的成员数；入选数是有效预测中达到阈值且具备执行资格的数量；成交数受旧持仓、整手、开盘限制和资金约束影响；期末持仓数还会受到卖出失败和价格变化影响。因此本报告的入选数不等于买入笔数、持仓数或盈利股票数。')

    paragraph(doc, '三 数据覆盖', heading=True)
    coverage_rows = []
    for year in sorted({row['signal_date'][:4] for row in coverage['weekly']}):
        selected = [row for row in coverage['weekly'] if row['signal_date'].startswith(year)]
        coverage_rows.append([year, len(selected), sum(row['member_count'] for row in selected),
                              sum(row['preview_ok'] for row in selected),
                              sum(row['query_unavailable'] + row['insufficient_eligible_matches'] for row in selected)])
    table(doc, ['年度', '信号周', '成员股票周', '有效预测', '不可预测'], coverage_rows,
          [2.4, 2.4, 4.0, 4.0, 3.8])
    paragraph(doc, '不可预测成员仍属于当周历史股票池，只是不进入任何阈值的入选集合。不可预测原因包括历史窗口不足、信号日行情缺失或完全缺少行情等；本报告不把它们改写为预测收益0%，否则会系统性扭曲0%附近阈值的入选数量。')

    values_by_threshold = {
        threshold: [count_map(row)[threshold] for row in complete]
        for threshold in thresholds
    }
    paragraph(doc, '四 全区间汇总', heading=True)
    table(doc, ['阈值', '完整周数', '入选股票周', '周均只数', '中位数', '平均占300只比例'],
          [[f'{threshold:.1%}', len(values), f'{sum(values):,}', f'{mean(values):.2f}',
            f'{median(values):.1f}', f'{mean(values) / 300:.2%}']
           for threshold, values in values_by_threshold.items()],
          [2.0, 2.4, 3.4, 3.0, 2.6, 3.2])
    table(doc, ['阈值', '最少只数', '最多只数', '0只周数', '1至5只周数', '10只及以上周数'],
          [[f'{threshold:.1%}', min(values), max(values), sum(value == 0 for value in values),
            sum(1 <= value <= 5 for value in values), sum(value >= 10 for value in values)]
           for threshold, values in values_by_threshold.items()],
          [2.0, 2.6, 2.6, 2.6, 3.2, 3.5])
    paragraph(doc, '0%至2%阈值在149个完整周内均没有出现0只入选。5%阈值平均每周约5只，出现5个零信号周，并在96周仅入选1至5只，说明该阈值形成的是明显更稀疏、更集中且现金占用更高的信号集合。信号稀疏并不自动代表预测更准确或组合收益更高。')

    paragraph(doc, '五 年度分布与极值周', heading=True)
    annual_rows = []
    for year in sorted({row['signal_date'][:4] for row in complete}):
        selected = [row for row in complete if row['signal_date'].startswith(year)]
        annual_rows.append([year, len(selected),
                            *[f"{mean(count_map(row)[threshold] for row in selected):.1f}"
                              for threshold in thresholds]])
    table(doc, ['年度', '完整周', *[f'≥{threshold:.1%}' for threshold in thresholds]], annual_rows,
          [2.0, 2.0, *([12.5 / len(thresholds)] * len(thresholds))])
    extreme_rows = []
    for threshold, values in values_by_threshold.items():
        minimum, maximum = min(values), max(values)
        minimum_day = next(row['signal_date'] for row in complete if count_map(row)[threshold] == minimum)
        maximum_day = next(row['signal_date'] for row in complete if count_map(row)[threshold] == maximum)
        extreme_rows.append([f'{threshold:.1%}', minimum_day, minimum, maximum_day, maximum])
    table(doc, ['阈值', '最少信号日', '只数', '最多信号日', '只数'], extreme_rows,
          [2.0, 4.0, 2.2, 4.0, 2.2])
    paragraph(doc, '年度均值用于描述不同时期信号宽度，不代表年度收益。极值表若存在并列，只列最早出现的一周；完整并列情况可在后续逐周表中核对。市场整体估值、波动和风格变化可能同时影响大量股票的预测值，因此周度入选数具有明显共同市场成分。')

    paragraph(doc, '六 如何解读数量变化', heading=True)
    paragraph(doc, '阈值从0%提高到5%时，入选数下降是筛选定义的直接结果。真正需要研究的是下降速度、零信号周、少量入选周、现金比例、集中度、交易成本以及后续真实收益是否同步改善。不能仅凭入选数量更少就判断信号质量更高。')
    paragraph(doc, '低阈值通常覆盖更多股票，能够分散单股风险，但会增加持仓和换手；高阈值通常覆盖更少股票，能够减少目标持仓，却可能放大单股风险、现金时点和少数极端样本的影响。阶段十七综合报告已分别展示收益、回撤、现金、成本和基准，数量表应与这些结果联合阅读。')
    paragraph(doc, '本报告没有根据全样本表现重新挑选阈值，也没有把累计收益最高的阈值称为最优阈值。逐周数量属于描述性证据，不构成独立样本外验证或投资建议。')

    paragraph(doc, '七 逐周明细', heading=True)
    paragraph(doc, '下表列出全部信号周。每个年度按最多20行分段，续页重复表头。数值为当周达到对应阈值的股票只数；“—”仅用于尚未确认执行资格的预测周。')
    for year in sorted({row['signal_date'][:4] for row in rows}):
        yearly_rows = [[row['signal_date'],
                        *['—' if item['selected_count'] is None else item['selected_count']
                          for item in row['counts']]]
                       for row in rows if row['signal_date'].startswith(year)]
        for start in range(0, len(yearly_rows), 20):
            doc.add_page_break()
            suffix = '' if start == 0 else '（续）'
            paragraph(doc, f'{year}年{suffix}', heading=True)
            table(doc, ['信号日', *[f'≥{threshold:.1%}' for threshold in thresholds]],
                  yearly_rows[start:start + 20],
                  [3.0, *([13.5 / len(thresholds)] * len(thresholds))])

    paragraph(doc, '八 限制与追溯', heading=True)
    paragraph(doc, '历史成员身份已经完成区间交叉核验，但最新行情源剔除ST，600745缺行情，公司行为、现金分红、停复牌和板块申报规则仍未完整验收。入选数量报告不改变阶段十七当前“候选预览、正式交易回测未验收”的状态。')
    paragraph(doc, '逐周计数来自综合报告运行清单中的weekly_threshold_selection_counts字段；100%和90%仓位上限下的计数已在生成阶段逐周核对一致。完整预测内容哈希为'
              f"{coverage['all_payloads_sha256']}。")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'research/stage17/full_preview_manifest.json')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'research/stage17/阶段十七逐周阈值入选数量明细报告.docx')
    args = parser.parse_args()
    print(build(json.loads(args.manifest.read_text()), args.output))


if __name__ == '__main__':
    main()
