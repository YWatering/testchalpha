"""Build the full candidate-preview Word report using bundled artifact runtimes."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from reportlab.graphics import renderSVG
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#333333', '#137F78', '#3465B4', '#C34848', '#8D5BB1', '#72852D', '#B97626', '#111111']


def font(run, *, bold=False):
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    fonts = run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ('ascii', 'hAnsi', 'cs'):
        fonts.set(qn(f'w:{key}'), 'Times New Roman')
    fonts.set(qn('w:eastAsia'), 'SimSun')


def paragraph(doc, text, *, heading=False):
    item = doc.add_paragraph(style='Heading 1' if heading else 'Normal')
    item.paragraph_format.line_spacing = 1.5
    item.paragraph_format.space_after = Pt(6)
    item.paragraph_format.keep_with_next = heading
    font(item.add_run(text), bold=heading)
    return item


def table(doc, headings, rows, widths):
    result = doc.add_table(rows=1, cols=len(headings))
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for column, width in zip(result.columns, widths):
        column.width = Cm(width)
    repeat = OxmlElement('w:tblHeader')
    result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for position, values in enumerate([headings, *rows]):
        cells = result.rows[0].cells if position == 0 else result.add_row().cells
        for column, (cell, value) in enumerate(zip(cells, values)):
            cell.width = Cm(widths[column])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(0)
            font(p.add_run(str(value)), bold=position == 0)
            props = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for side in ('top', 'bottom', 'left', 'right'):
                margin = OxmlElement(f'w:{side}')
                margin.set(qn('w:w'), '85')
                margin.set(qn('w:type'), 'dxa')
                margins.append(margin)
            props.append(margins)
            borders = OxmlElement('w:tcBorders')
            for side in ('top', 'bottom', 'left', 'right'):
                edge = OxmlElement(f'w:{side}')
                edge.set(qn('w:val'), 'single')
                edge.set(qn('w:sz'), '4')
                edge.set(qn('w:color'), 'D9D9D9')
                borders.append(edge)
            props.append(borders)
            if position == 0:
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'), 'DFEAF2')
                props.append(shade)
            if position:
                no_split = OxmlElement('w:cantSplit')
                cell._tc.getparent().get_or_add_trPr().append(no_split)
    paragraph(doc, '')


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def plot_account_series(folder, runs, cap, output, *, field, node, sharp):
    if 'TimesNewRoman' not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont('TimesNewRoman', '/System/Library/Fonts/Supplemental/Times New Roman.ttf'))
    drawing = Drawing(720, 340)
    chart = LinePlot()
    chart.x, chart.y, chart.width, chart.height = 60, 80, 600, 235
    series, names, days = [], [], None
    for run in runs:
        if run['total_weight'] != cap:
            continue
        suffix = f"{run['name']}-t{run['threshold'] if run['threshold'] is not None else 'all'}-g{cap:g}"
        rows = load_csv(folder / f'{suffix}-daily.csv')
        dates = [row['date'] for row in rows]
        if days is not None and dates != days:
            raise ValueError('chart calendars differ')
        days = dates
        values = [float(row['equity']) / run['parameters']['initial_capital'] if field == 'nav'
                  else float(row['cash']) / float(row['equity']) for row in rows]
        series.append(list(enumerate(values)))
        names.append('Pool EW' if run['threshold'] is None else f"Threshold {run['threshold']:.1%}")
    if field == 'nav':
        rows = load_csv(folder / 'etf-510300-daily.csv')
        if [row['date'] for row in rows] != days:
            raise ValueError('ETF chart calendar differs')
        series.append([(i, float(row['equity']) / runs[0]['parameters']['initial_capital']) for i, row in enumerate(rows)])
        names.append('510300 ETF')
    chart.data = series
    chart.joinedLines = 1
    chart.xValueAxis.valueMin, chart.xValueAxis.valueMax = 0, len(days) - 1
    steps = sorted({round((len(days) - 1) * number / 4) for number in range(5)})
    chart.xValueAxis.valueSteps = steps
    chart.xValueAxis.labelTextFormat = lambda value: days[min(len(days) - 1, max(0, round(value)))][:7]
    chart.yValueAxis.labelTextFormat = (lambda value: f'{value:.2f}') if field == 'nav' else (lambda value: f'{value:.0%}')
    if field == 'cash':
        chart.yValueAxis.valueMin, chart.yValueAxis.valueMax = 0, 1
    chart.yValueAxis.visibleGrid = True
    chart.yValueAxis.gridStrokeColor = HexColor('#DDDDDD')
    chart.xValueAxis.labels.fontSize = chart.yValueAxis.labels.fontSize = 15
    chart.xValueAxis.labels.fontName = chart.yValueAxis.labels.fontName = 'TimesNewRoman'
    for index, name in enumerate(names):
        color = HexColor(COLORS[index % len(COLORS)])
        chart.lines[index].strokeColor = color
        chart.lines[index].strokeWidth = 1.3
        x, y = 60 + index % 4 * 164, 48 - index // 4 * 20
        drawing.add(Line(x, y, x + 20, y, strokeColor=color, strokeWidth=1.7))
        drawing.add(String(x + 25, y - 3, name, fontName='TimesNewRoman', fontSize=14))
    drawing.add(chart)
    svg = output.with_suffix('.svg')
    svg.write_text(renderSVG.drawToString(drawing), encoding='utf-8')
    code = 'require(process.argv[1])(process.argv[2],{density:180}).flatten({background:"#FFFFFF"}).png().toFile(process.argv[3]).catch(e=>{console.error(e);process.exit(1)})'
    subprocess.run([str(node), '-e', code, str(sharp), str(svg), str(output)], check=True)
    return output


def build(manifest, output, *, node, sharp):
    if (manifest['format'] != 'stage17-full-preview-report-v1'
            or not manifest['full_candidate_prediction_completed'] or manifest['formal_stage17_accepted']):
        raise ValueError('requires a completed full-range candidate preview, not a formal acceptance claim')
    coverage, runs = manifest['coverage'], manifest['runs']
    provenance = manifest['provenance']
    params = provenance['identity']['parameters']
    folder = ROOT / manifest['local_ledgers']
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2.2)
    section.left_margin = section.right_margin = Cm(2.2)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.line_spacing = 1.5
    page_run = footer.add_run()
    font(page_run)
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    page_run._r.addnext(field)
    for name in ('Normal', 'Title', 'Heading 1', 'Heading 2', 'Footer'):
        style = doc.styles[name]
        style.font.name, style.font.size = 'Times New Roman', Pt(12)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.5
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    title = doc.add_paragraph(style='Title')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    font(title.add_run('阶段十七全区间候选预览报告'), bold=True)
    paragraph(doc, '本报告汇总更新后网站的ColProj周频预测和100万元连续账户模拟，比较收益阈值、仓位上限及基准。全区间计算和历史成份交叉核验已经完成，但公司行为、历史ST覆盖和历史成交规则仍有限制，不能视为正式可投资回测或最优阈值证明。')
    paragraph(doc, '一 研究范围和预测口径', heading=True)
    paragraph(doc, f"预测覆盖{coverage['signal_week_count']}周、{coverage['recorded_stock_weeks']:,}个股票—周。"
              f"有效预测{coverage['status_counts'].get('preview_ok', 0):,}条；查询不可用{coverage['status_counts'].get('query_unavailable', 0):,}条；"
              f"合格匹配不足{coverage['status_counts'].get('insufficient_eligible_matches', 0):,}条。所有缺失保留，不填零。")
    paragraph(doc, f"可评价账户的信号区间为{provenance['start']}至{provenance['end']}，期末估值{provenance['valuation_end']}。"
              f"仅预测而不计真实未来收益的日期为：{'、'.join(manifest['prediction_only_dates']) or '无'}。")
    paragraph(doc, '形态使用阶段16最新库的收益率重建OHLC，三尺度各20根、64×64像素；月、周、日每根分别合并20、5、1个交易日。交易5日预测用下一交易日原始开盘至市场第5日原始收盘的历史标签。相似样本标签必须在查询日已可见，查询自身未来结果不参与选股。CNN本轮暂缓，不新增切分验证。')
    paragraph(doc, f"月周日权重分别为{params['month_weight']:g}、{params['week_weight']:g}、{params['day_weight']:g}，"
              f"取最近{params['top_k']}个合格历史样本，形态距离经温度{params['similarity_temperature']:g}的指数函数转换并归一化为相似权重。"
              '预测为历史交易5日收益的相似度加权均值。本轮不额外以稳定性指标筛选股票；稳定性和近似均值区间不等于已校准的未来收益置信保证。')
    paragraph(doc, '研究执行链', heading=True)
    paragraph(doc, '第一步，在每个周度信号日从当时已经生效的沪深300历史成员中确定300只候选；第二步，用截至信号日可见的重建OHLC绘制月、周、日三尺度图像；第三步，通过网站共享ColProj服务检索历史相似样本，并只保留其未来5日标签在查询日已经完整可见的样本；第四步，将相似样本的交易5日收益按形态距离转换的权重加权，得到每只股票的预测收益；第五步，按预设阈值形成入选集合，再进入仓位分配、成交限制、费用和连续账户模拟。实际未来收益只在事后评价阶段读取，不参与前四步。')
    paragraph(doc, '预测、入选、目标仓位、实际成交、期末持仓和最终收益是六个不同层次。预测值达到阈值只说明形成了候选信号；资金上限决定目标金额；整手、行情缺失和交易限制决定能否成交；旧持仓和价格变化决定期末持仓；最终收益还取决于买卖价格、费用和后续市场表现。报告中的表格按这一顺序解释，不能把“入选”直接等同于“买入成功”或“盈利”。')
    paragraph(doc, '二 股票池与覆盖', heading=True)
    paragraph(doc, '每周使用按时点生效的300只历史成员，不把当前名单直接倒填历史。官方调整公告链已与2024年1月独立归档起点、7个中间或末端快照及2026年11月官方锚交叉核验，150周正式名单与预测使用名单完全一致。起点归档上游为WGLH二级来源，需要披露；最新行情剔除ST且600745缺行情，价格覆盖仍存在生存者偏差风险。')
    paragraph(doc, '覆盖审计中1,205个可绘图查询没有旧索引键，网页可现场生成查询特征，因此不直接判为不可预测。但既有索引构建要求未来20日数据可得，而本轮交易标签仅需5日；历史相似候选范围仍受该旧门槛限制，本轮未重建索引消除此限制。')
    year_rows = []
    for year in sorted({row['signal_date'][:4] for row in coverage['weekly']}):
        selected = [row for row in coverage['weekly'] if row['signal_date'].startswith(year)]
        year_rows.append([year, len(selected), sum(row['member_count'] for row in selected),
                          sum(row['preview_ok'] for row in selected),
                          sum(row['query_unavailable'] + row['insufficient_eligible_matches'] for row in selected)])
    table(doc, ['年度', '周数', '股票周数', '有效预测', '不可预测'], year_rows, [2.2, 2.2, 4.0, 4.0, 4.2])
    paragraph(doc, '三 仓位和执行规则', heading=True)
    paragraph(doc, '初始资金100万元，后续以当次调仓前净资产计权。单股目标上限10%，组合目标上限分别100%和90%。入选N只时，每只目标权重为min(10%, G/N)；无入选则目标为现金。一只达标仅目标投入10%，不自动补足组合上限。')
    paragraph(doc, '连续账户不按周重置资金。周信号后下一交易日原始开盘调仓，先卖后买；不能成交的预算留现金，无法卖出的旧持仓占预算。佣金万分之三且最低5元，买卖各万分之五滑点，股票卖出印花税假设万分之五，统一100股整手。价格漂移或受限持仓可使实际占比偏离目标。')
    paragraph(doc, '固定5日标签只用于预测评价；连续账户在下一信号日收盘估值，末周按完整标签收盘估值，避免节假日区间重叠。最大回撤按逐交易日收盘净值计算，不是周末采样或盘中回撤。逐日现金和净值均与周度账户对账。')
    cases = [case for case in manifest.get('small_selection_cases', []) if case['total_weight'] == 1]
    if cases:
        paragraph(doc, '少量入选的真实案例', heading=True)
        paragraph(doc, '每种0至5只达标情形最多列一例，未出现的不虚构。目标投入按该次调仓前权益计算，不代表一定成交；现金和持仓跨周延续，不能卖出的旧持仓仍占预算。')
        table(doc, ['信号日', '阈值', '达标数', '目标投入元', '目标现金元'],
              [[case['signal_date'], f"{case['threshold']:.1%}", case['selected_count'],
                f"{case['target_amount']:,.0f}", f"{case['target_cash']:,.0f}"] for case in cases],
              [3.5, 2.2, 2.2, 4.3, 4.4])
    paragraph(doc, '四 阈值和同池基准比较', heading=True)
    paragraph(doc, '六档阈值在同一期间比较，不根据最高收益反向修改参数。同池等权是相同候选池和成本下的目标规则，不是沪深300官方指数；整手门槛和成交限制会导致实际持仓不足300只、残留现金及等权偏离。')
    for cap in sorted({run['total_weight'] for run in runs}, reverse=True):
        group = [run for run in runs if run['total_weight'] == cap]
        paragraph(doc, f'组合目标上限{cap:.0%}', heading=True)
        baseline = next(run['metrics']['cumulative_return'] for run in group if run['name'] == 'member_equal_weight')
        def label(run):
            return '同池等权' if run['threshold'] is None else f"≥{run['threshold']:.1%}"
        table(doc, ['策略', '累计收益', '年化收益', '日度回撤', '超额百分点'],
              [[label(run), f"{run['metrics']['cumulative_return']:.2%}", f"{run['metrics']['annualized_return']:.2%}",
                f"{run['metrics']['daily_max_drawdown']:.2%}", f"{100 * (run['metrics']['cumulative_return'] - baseline):+.2f}"] for run in group],
              [2.6, 3.3, 3.3, 3.3, 4.1])
        table(doc, ['策略', '平均持仓', '平均现金', '成本元', '最大单股占比'],
              [[label(run), f"{run['metrics']['average_holding_count']:.1f}", f"{run['metrics']['average_cash_ratio']:.1%}",
                f"{run['metrics']['total_transaction_cost']:,.0f}", f"{run['metrics']['max_daily_position_weight']:.2%}"] for run in group],
              [2.6, 3.0, 3.0, 3.7, 4.3])
        account_summary = json.loads((folder / 'summary.json').read_text())
        summaries = [row for row in account_summary['runs'] if row['total_weight'] == cap]
        table(doc, ['策略', '入选股票周', '无达标周', '成交笔数', '受阻笔数'],
              [[label(row), f"{sum(week['selected_count'] for week in row['weekly']):,}",
                sum(week['selected_count'] == 0 for week in row['weekly']),
                f"{row['metrics']['executed_trade_count']:,}", f"{row['metrics']['blocked_trade_count']:,}"]
               for row in summaries], [2.6, 3.8, 2.6, 3.8, 3.8])
    paragraph(doc, '超额百分点为两组累计净收益之差，不是相对净值比；年化按每年52个周度观察折算。实际单股占比取各日收盘市值除净资产的最大值，不是调仓目标。')
    paragraph(doc, '逐周入选数量附件', heading=True)
    paragraph(doc, '逐周入选数量已移至独立Word附件《阶段十七逐周阈值入选数量明细报告》。附件覆盖150个信号日和0%、0.5%、1%、1.5%、2%、5%六档阈值，并给出总量、均值、中位数、最小值、最大值、零信号周、少量入选周和年度均值。综合报告只保留累计口径，避免150行明细打断收益、风险和基准比较。')
    paragraph(doc, '入选数量使用预测有效且下一执行日资格允许的股票，并采用“预测5日收益率大于等于阈值”的比较符号。100%和90%组合目标上限不会改变是否入选，只改变入选后的目标权重，因此附件只列一套逐周计数。2026-11-27只有预测、下一执行日资格尚未确认，以“—”表示而不是0。')
    paragraph(doc, '自然年收益分解', heading=True)
    paragraph(doc, '按日度净值分自然年，跨年衔接上年末收盘净值。2024年从首次信号日开始，2026年截至11月27日，首末年不是全年收益。这是完整区间描述，不新增切分验证。')
    years = sorted({item['year'] for run in runs for item in run['annual_returns']})
    for cap in (1, .9):
        paragraph(doc, f'组合目标上限{cap:.0%}', heading=True)
        annual_rows = [['同池等权' if run['threshold'] is None else f"≥{run['threshold']:.1%}",
                        *[f"{next(item['net_return'] for item in run['annual_returns'] if item['year'] == year):.2%}"
                          for year in years]] for run in runs if run['total_weight'] == cap]
        annual_rows.append(['510300 ETF', *[f"{next(item['net_return'] for item in manifest['etf_control']['annual_returns'] if item['year'] == year):.2%}" for year in years]])
        table(doc, ['策略', *years], annual_rows, [3.4, *([13.2 / len(years)] * len(years))])
    diagnostics = manifest.get('prediction_diagnostics')
    if diagnostics:
        paragraph(doc, '预测与实际毛收益', heading=True)
        paragraph(doc, '下表只对真实5日标签齐全且执行资格允许的入选股票—周作等权描述，不扣成本，也不施加仓位比例，不等于组合收益。标签缺失不填零，不反过来影响选股。相关样本不能直接当作独立观测。')
        table(doc, ['阈值', '可评估股票周', '预测均值', '实际毛均值', '实际正收益比例'],
              [[f"{row['threshold']:.1%}", f"{row['stock_weeks']:,}",
                *[f"{row[key]:.2%}" if row[key] is not None else '无样本'
                  for key in ('predicted_mean', 'realized_gross_mean', 'realized_positive_fraction')]]
               for row in diagnostics['thresholds']], [2.2, 3.7, 3.4, 3.5, 3.8])
        paragraph(doc, '预测均值随阈值提高而上升是筛选规则的机械结果，不代表真实收益也必然同步提高。实际毛收益均值、正收益比例、扣费后组合收益和回撤必须分别观察。所有股票—周并非相互独立，同一周共同市场冲击和相邻周持有区间会形成相关性，因此该表属于描述性诊断，不能单独用来证明阈值有效。')
    paragraph(doc, '五 集中度与独立宽基对照', heading=True)
    controls = {run['threshold']: run for run in manifest.get('uncapped_runs', []) if run['name'] == 'colproj'}
    if controls:
        paragraph(doc, '以下对照使用同一预测与100%组合上限，只将单股目标上限从10%改为100%。取消上限只用于分析集中风险，不是默认交易方案。')
        table(doc, ['阈值', '有限仓收益', '无上限收益', '有限仓回撤', '无上限回撤'],
              [[f"{run['threshold']:.1%}", f"{run['metrics']['cumulative_return']:.2%}",
                f"{controls[run['threshold']]['metrics']['cumulative_return']:.2%}", f"{run['metrics']['daily_max_drawdown']:.2%}",
                f"{controls[run['threshold']]['metrics']['daily_max_drawdown']:.2%}"]
               for run in runs if run['name'] == 'colproj' and run['total_weight'] == 1], [2.2, 3.6, 3.6, 3.6, 3.6])
    etf = manifest['etf_control']['metrics']
    paragraph(doc, f"510300 ETF从首次执行日开盘买入并持有，单一宽基ETF豁免10%单股上限，印花税假设为零，其余资金、佣金、滑点和整手口径相同。"
              f"区间净收益{etf['cumulative_return']:.2%}，日度收盘最大回撤{etf['daily_max_drawdown']:.2%}，交易成本{etf['total_transaction_cost']:,.2f}元。"
              'ETF和股票账户均是原始价格收益，未包含现金分红总回报。')
    paragraph(doc, '结果解读要点', heading=True)
    paragraph(doc, '本区间内，5%阈值组合的累计净收益在六档阈值中较高，但它平均每周仅入选约5只股票，存在5个零信号周，并在大量周保留较高现金。该结果同时受到少数股票表现、现金时点、交易成本和样本区间影响，不能据此认定5%是最优或未来可复现阈值。')
    paragraph(doc, '0%至2%阈值形成更宽的持仓集合，分散度较高但换手和交易成本也更高。阈值提高会机械地减少入选数量，却不保证回撤下降或收益提高；例如2%组合在本区间的累计收益和回撤均弱于部分更低或更高阈值。阈值应结合收益、回撤、现金利用、持仓集中度、交易成本和统计稳定性共同评价。')
    paragraph(doc, '同池等权用于回答“如果不使用预测筛选，按相同候选池和账户规则会怎样”；510300用于提供独立宽基参照。两者目的不同。当前所有ColProj组合都没有在本区间超过510300累计净收益，而且ETF与股票账户均未包含现金分红总回报，因此这里只能报告相对表现，不能直接推出策略不具研究价值或已经具备投资价值。')
    paragraph(doc, '六 净值与现金曲线', heading=True)
    chart_dir = ROOT / 'research/stage17/charts'
    chart_dir.mkdir(exist_ok=True)
    for cap in (1, .9):
        for field, caption in [('nav', '收盘净值 初始为1'), ('cash', '收盘现金占净资产比例')]:
            image = plot_account_series(folder, runs, cap, chart_dir / f'{field}-g{cap:g}.png', field=field, node=node, sharp=sharp)
            paragraph(doc, f'组合目标上限{cap:.0%} {caption}').paragraph_format.keep_with_next = True
            doc.add_picture(str(image), width=Cm(16.5))
    paragraph(doc, '七 尚未通过的验收和解读边界', heading=True)
    for text in (
        '历史成员区间已经完成独立快照交叉核验；起点使用同期二级归档而非中证官方历史文件，正式论文需要披露来源层级。',
        '原始股数尚未处理送转，未纳入现金分红，历史ST、停复牌及板块申报规则仍有限制。收益率重建图像不能代替持仓股数和公司行为处理。',
        '目前的沪深300候选池与旧50只池在价格版本及标签等方面存在差异，未完成只改变股票池的隔离比较，不能把收益差全部归因于换池。',
        '本报告不进行阈值事后最优的有效性宣称，也不把全样本比较称为独立样本外选参；累计收益高不等于多数周稳定占优。',
        '逐周覆盖、完整逐周收益对照见同目录Markdown报告；预测、匹配、逐日及逐周净值、逐笔成交和持仓明细保存在本地数据目录。',
    ):
        paragraph(doc, text)
    paragraph(doc, f"全部预测内容哈希为{coverage['all_payloads_sha256']}。")
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'research/stage17/full_preview_manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/stage17/阶段十七全区间预览报告.docx')
    parser.add_argument('--node', type=Path, required=True)
    parser.add_argument('--sharp', type=Path, required=True)
    args = parser.parse_args()
    print(build(json.loads(args.manifest.read_text()), args.output, node=args.node, sharp=args.sharp))


if __name__ == '__main__':
    main()
