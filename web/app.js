const state = {
  result: null,
  horizons: [1, 5, 10, 20],
  ordinaryHorizons: [1, 5, 10, 20],
  researchStatus: null,
  chartSize: 64,
  priceBasis: 'raw',
  sourceHash: null,
  instruments: [],
  availableModels: ['colproj'],
  cnnSymbols: new Set(),
  datesReady: false,
  validDates: new Set(),
  searching: false,
  dateRequestId: 0,
};

const $ = (selector) => document.querySelector(selector);
const isResearch = () => $('#mode-input').value === 'stage17_weekly';
const escapeHtml = (value) => String(value).replace(/[&<>'"]/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
}[char]));
const formatPercent = (value) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  const number = Number(value) * 100;
  return `${number >= 0 ? '+' : ''}${number.toFixed(2)}%`;
};
const formatDistance = (value) => Number(value).toFixed(4);
const chartLabel = { monthly: '月线 · 20D/根', weekly: '周线 · 5D/根', daily: '日线 · 1D/根', future: '未来 · 20D' };
const statusLabel = {
  pending: '数据不足',
  failed: '同步失败',
  index_pending: '待建立索引',
  insufficient_history: '历史长度不足',
};

const symbolName = (symbol) => {
  const item = state.instruments.find((candidate) => candidate.symbol === symbol);
  return item && item.name && item.name !== symbol ? `${symbol}·${item.name}` : symbol;
};

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...options });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || '请求失败');
  return payload;
}

function setNotice(message, tone = '') {
  const notice = $('#notice');
  notice.textContent = message;
  notice.className = `notice ${tone}`.trim();
}

function setImageCard(name, src) {
  const dimension = `${state.chartSize} × ${state.chartSize}`;
  return `<article class="chart-card"><div class="chart-card-header"><strong>${chartLabel[name] || name}</strong><span data-chart-dimension>${dimension}</span></div><div class="chart-frame"><img src="${src}" alt="${chartLabel[name] || name} K 线图" /></div></article>`;
}

function renderQuery(query) {
  $('#query-title').textContent = `${symbolName(query.symbol)} · ${query.date}`;
  const basisLabel = state.priceBasis === 'reconstructed' ? '价格口径：收益率重建可比价格' : '价格口径：原始 OHLC';
  $('#query-meta').textContent = `${basisLabel} · 历史窗口已构建 · 未来图不参与检索`;
  $('#query-charts').innerHTML = ['monthly', 'weekly', 'daily']
    .map((name) => setImageCard(name, query.charts[name])).join('');
}

function returnClass(value) {
  if (value === null || value === undefined) return '';
  return Number(value) >= 0 ? 'positive' : 'negative';
}

function renderStats(horizon) {
  if (!state.result) return;
  const stat = state.result.statistics[String(horizon)];
  if (!stat) return;
  const cards = [
    ['加权平均收益', formatPercent(stat.weighted_mean)],
    ['简单平均收益', formatPercent(stat.mean)],
    ['加权标准差', formatPercent(stat.weighted_std)],
    ['稳定性得分', stat.signal_strength === null || !Number.isFinite(Number(stat.signal_strength)) ? '—' : Number(stat.signal_strength).toFixed(2)],
    ['有效样本数', stat.effective_sample_size === null ? '—' : Number(stat.effective_sample_size).toFixed(1)],
    ['95%区间下界', formatPercent(stat.lower_bound)],
  ];
  $('#stats-grid').innerHTML = cards.map(([label, value], index) => `<div class="stat-card"><span>${label}</span><strong class="${returnClass(index === 0 ? stat.weighted_mean : stat.mean)}">${value}</strong></div>`).join('');
  $('#distribution-caption').textContent = `${isResearch() ? '次日开盘至第5交易日收盘' : `未来 ${horizon} 个交易日`} · ${stat.count} 个历史样本`;
  renderDistribution(stat);
}

function renderDistribution(stat) {
  const container = $('#distribution-chart');
  const edges = stat.histogram.edges || [];
  const counts = stat.histogram.counts || [];
  const kdeX = stat.kde.x || [];
  const kdeY = stat.kde.density || [];
  if (!counts.length) {
    container.innerHTML = '<div class="empty-state">没有可用的收益分布数据。</div>';
    return;
  }
  const width = 760; const height = 250; const left = 42; const right = 16; const top = 16; const bottom = 32;
  const plotWidth = width - left - right; const plotHeight = height - top - bottom;
  const maxCount = Math.max(...counts, 1); const maxDensity = Math.max(...kdeY, 1e-9);
  const minX = Math.min(edges[0], ...kdeX); const maxX = Math.max(edges[edges.length - 1], ...kdeX);
  const xScale = (value) => left + ((value - minX) / (maxX - minX || 1)) * plotWidth;
  const yCount = (value) => top + plotHeight - (value / maxCount) * plotHeight;
  const yDensity = (value) => top + plotHeight - (value / maxDensity) * plotHeight;
  const bars = counts.map((count, index) => {
    const x = xScale(edges[index]) + 1;
    const next = xScale(edges[index + 1]) - 1;
    const barWidth = Math.max(1, next - x);
    return `<rect class="bar" x="${x}" y="${yCount(count)}" width="${barWidth}" height="${top + plotHeight - yCount(count)}" />`;
  }).join('');
  const path = kdeX.map((value, index) => `${index ? 'L' : 'M'} ${xScale(value).toFixed(2)} ${yDensity(kdeY[index]).toFixed(2)}`).join(' ');
  const zero = minX <= 0 && maxX >= 0 ? `<line class="axis-line" x1="${xScale(0)}" y1="${top}" x2="${xScale(0)}" y2="${top + plotHeight}" />` : '';
  container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="收益直方图和 KDE 曲线"><line class="axis-line" x1="${left}" y1="${top + plotHeight}" x2="${width - right}" y2="${top + plotHeight}" />${zero}${bars}<path class="kde-line" d="${path}" /><text class="axis-label" x="${left}" y="${height - 8}">${formatPercent(minX)}</text><text class="axis-label" text-anchor="end" x="${width - right}" y="${height - 8}">${formatPercent(maxX)}</text><text class="axis-label" x="${left}" y="${top - 2}">${maxCount} 样本</text></svg>`;
}

function renderResults(result) {
  const matches = result.matches || [];
  const model = result.model || {};
  const modelName = model.name === 'cnn' ? 'CNN · 实验版' : 'ColProj';
  const modelVersion = model.model_version || '版本未知';
  const indexVersion = model.index_version || '索引版本未知';
  const basisLabel = state.priceBasis === 'reconstructed' ? '收益率重建价格' : '原始 OHLC';
  $('#query-meta').textContent = `${modelName} · ${basisLabel} · 模型 ${modelVersion} · 索引 ${indexVersion}`;
  if (result.research) {
    const info = result.research;
    const entryStatus = info.entry_qualification === 'pending_market_calendar' ? '执行日历待补充，入场资格待确认' : info.eligible_for_entry ? '未标记已知执行日前调出' : '已知执行日前调出，不纳入新买入';
    $('#research-status').textContent = `周频联调预览 · 候选历史成员（未验收） · ${entryStatus} · 计划执行 ${info.entry_date || '下一交易日待补充'} · 5日标签截至 ${info.label_exit_date || '未来数据未齐'}。${info.warnings.join(' ')}`;
  }
  $('#result-count').textContent = `${matches.length} 个样本`;
  if (!matches.length) {
    $('#results-table-body').innerHTML = `<tr><td colspan="${3 + state.horizons.length}" class="table-empty">没有符合条件的历史样本。</td></tr>`;
    $('#result-cards').innerHTML = '';
    return;
  }
  $('#results-table-body').innerHTML = matches.map((match) => {
    const returns = match.returns || {};
    return `<tr><td class="rank-cell">${match.rank}</td><td class="sample-cell"><strong>${escapeHtml(symbolName(match.symbol))}</strong><span>${escapeHtml(match.date)}</span></td><td class="distance-cell">${formatDistance(match.distance)}</td>${state.horizons.map((horizon) => `<td class="${returnClass(returns[String(horizon)])}">${formatPercent(returns[String(horizon)])}</td>`).join('')}</tr>`;
  }).join('');
  $('#result-cards').innerHTML = matches.map((match) => {
    const returns = match.returns || {};
    const chartNames = ['monthly', 'weekly', 'daily'];
    const charts = chartNames.map((name) => `<div class="mini-chart"><span>${chartLabel[name]}</span><img src="${match.charts[name]}" alt="${chartLabel[name]}" /></div>`).join('');
    const allCharts = charts + (match.future_chart ? `<div class="mini-chart"><span>${chartLabel.future}</span><img src="${match.future_chart}" alt="未来 20 日走势" /></div>` : '');
    const labelDates = isResearch() ? `<span>入场 ${escapeHtml(match.entry_date)} · 标签可得 ${escapeHtml(match.label_available_date)}</span>` : '';
    return `<article class="match-card"><div class="match-card-top"><div class="match-card-title">#${match.rank} · ${escapeHtml(symbolName(match.symbol))} <span class="match-card-distance">${escapeHtml(match.date)} · 距离 ${formatDistance(match.distance)} · 权重 ${(Number(match.similarity_weight || 0) * 100).toFixed(1)}%</span></div></div><div class="match-chart-grid">${allCharts}</div><div class="match-return-row">${state.horizons.map((horizon) => `<span>${isResearch() ? '交易5D' : `未来 ${horizon}D`} <strong class="${returnClass(returns[String(horizon)])}">${formatPercent(returns[String(horizon)])}</strong></span>`).join('')}${labelDates}</div></article>`;
  }).join('');
}

function updateWeights() {
  $('#month-weight-value').textContent = Number($('#month-weight').value).toFixed(2);
  $('#week-weight-value').textContent = Number($('#week-weight').value).toFixed(2);
}

async function loadDates(symbol, keepCurrent = false) {
  const requestId = ++state.dateRequestId;
  state.datesReady = false;
  state.validDates = new Set();
  $('#date-input').disabled = true;
  updateSearchAvailability();
  setNotice(`${symbolName(symbol)} · 正在读取可检索日期`);
  const mode = $('#mode-input').value;
  const payload = await api(`/api/valid-dates?symbol=${encodeURIComponent(symbol)}&mode=${mode}`);
  if (requestId !== state.dateRequestId || $('#symbol-input').value !== symbol) return;
  const dates = payload.dates || [];
  state.validDates = new Set(dates);
  const dateInput = $('#date-input');
  dateInput.min = dates[0] || '';
  dateInput.max = dates[dates.length - 1] || '';
  if (!keepCurrent || !dates.includes(dateInput.value)) dateInput.value = dates[dates.length - 1] || '';
  state.datesReady = dates.length > 0;
  dateInput.disabled = !state.datesReady;
  updateSearchAvailability();
  if (!state.datesReady) {
    setNotice(isResearch() ? `${symbolName(symbol)} 暂无候选历史成员周度信号，或历史窗口不足。` : `${symbolName(symbol)} 暂无可检索日期：需要 ${payload.required_history} 个历史交易日及 ${payload.required_future} 个后续交易日。`);
  } else {
    setNotice(`${symbolName(symbol)} · 行情截止 ${payload.latest_trading_date || dates[dates.length - 1]} · 可评估日期 ${dates[0]} 至 ${dates[dates.length - 1]}`);
  }
}

function updateSearchAvailability() {
  const validDate = state.validDates.has($('#date-input').value);
  $('#date-input').setCustomValidity(state.datesReady && !validDate ? '请选择可检索的信号交易日。' : '');
  $('#search-button').disabled = state.searching || !state.datesReady || !validDate;
}

function clearResult() {
  state.result = null;
  if (isResearch()) {
    $('#research-status').textContent = `交易5D：下一交易日开盘至第5交易日收盘。${(state.researchStatus?.warnings || []).join(' ')}`;
  }
  $('#query-title').textContent = '当前样本';
  $('#query-meta').textContent = '等待查询';
  $('#query-charts').innerHTML = '<div class="empty-state">暂无查询图</div>';
  $('#stats-grid').innerHTML = ['加权平均收益', '简单平均收益', '加权标准差', '稳定性得分', '有效样本数', '95%区间下界']
    .map((label) => `<div class="stat-card"><span>${label}</span><strong>—</strong></div>`).join('');
  $('#distribution-chart').innerHTML = '<div class="empty-state">暂无分布数据</div>';
  $('#distribution-caption').textContent = '暂无分布数据';
  $('#result-count').textContent = '0 个样本';
  $('#results-table-body').innerHTML = `<tr><td colspan="${3 + state.horizons.length}" class="table-empty">暂无查询结果</td></tr>`;
  $('#result-cards').innerHTML = '';
}

function renderSymbolOptions(keepCurrent = true) {
  const symbolInput = $('#symbol-input');
  const current = keepCurrent ? symbolInput.value : '';
  symbolInput.innerHTML = state.instruments.map((item) => {
    const status = item.status && item.status !== 'ready'
      ? `（${statusLabel[item.status] || item.status}）`
      : '';
    return `<option value="${escapeHtml(item.symbol)}">${escapeHtml(symbolName(item.symbol))}${status}</option>`;
  }).join('');
  if (state.instruments.some((item) => item.symbol === current)) symbolInput.value = current;
  updateModelAvailability();
  if (symbolInput.value) loadDates(symbolInput.value, keepCurrent).catch((error) => setNotice(error.message, 'error'));
}

function updateModelAvailability() {
  const cnnOption = $('#model-input').querySelector('option[value="cnn"]');
  if (!cnnOption) return;
  const symbol = $('#symbol-input').value;
  const instrument = state.instruments.find((item) => item.symbol === symbol);
  const insufficient = instrument?.status === 'insufficient_history';
  const researchAllowed = !isResearch() || (state.researchStatus?.active_models || ['colproj']).includes('cnn');
  const supported = researchAllowed && state.availableModels.includes('cnn') && state.cnnSymbols.has(symbol);
  cnnOption.hidden = !researchAllowed;
  cnnOption.disabled = !supported;
  cnnOption.textContent = !researchAllowed ? 'CNN · 本轮暂缓' : supported ? 'CNN · 128D（实验版）' : insufficient ? 'CNN · 历史长度不足' : 'CNN · 当前股票索引待建';
  if (!supported && $('#model-input').value === 'cnn') {
    $('#model-input').value = 'colproj';
    setNotice(!researchAllowed ? '本轮周频研究仅使用 ColProj。' : `${symbolName(symbol)} ${insufficient ? '历史长度不足' : '尚未建立 CNN 索引'}，已切换为 ColProj。`);
  }
}

async function bootstrap() {
  clearResult();
  updateSearchAvailability();
  try {
    const [health, symbols, config, research] = await Promise.all([api('/api/health'), api('/api/symbols?limit=20000'), api('/api/retrieval/config'), api('/api/stage17/status').catch(() => ({ available: false }))]);
    state.researchStatus = research;
    const researchOption = $('#mode-input').querySelector('option[value="stage17_weekly"]');
    researchOption.disabled = !research.available;
    researchOption.textContent = research.available ? '阶段17 · 周频预览' : '阶段17 · 尚未配置';
    $('#health-label').textContent = '数据服务在线';
    $('.status-dot').classList.add('online');
    const dataset = health.dataset || {};
    state.sourceHash = health.source_hash;
    const endpointName = dataset.endpoint === 'sina' ? 'Sina' : dataset.endpoint === 'eastmoney' ? 'Eastmoney' : '';
    const sourceName = dataset.provider === 'akshare' ? `AKShare${endpointName ? ` · ${endpointName}` : ''}` : dataset.provider === 'synthetic' ? '合成演示' : dataset.provider === 'csmar_local_xlsx' ? 'CSMAR 导入快照' : '本地文件';
    const adjustName = dataset.adjust ? ` · ${dataset.adjust}` : '';
    const storageName = health.storage === 'sqlite' ? ' · SQLite' : '';
    const indexName = health.models?.colproj?.available ? ' · ColProj 索引' : '';
    const cnnName = health.models?.cnn?.available ? ' · CNN 索引' : '';
    const priceName = health.price_basis === 'reconstructed' ? ' · 收益率重建价格' : ' · 原始 OHLC';
    const indexCoverage = health.index?.indexed_symbols
      ? ` · 有效索引 ${health.index.effective_indexed_symbols ?? health.index.indexed_symbols}/${symbols.total ?? health.symbols}`
      : '';
    const latestDate = dataset.data_end_date || health.coverage?.latest_trading_date;
    $('#data-chip').textContent = `${symbols.total ?? health.symbols} 只股票${indexCoverage} · ${sourceName}${adjustName}${storageName}${priceName}${indexName}${cnnName}${latestDate ? ` · 截止 ${latestDate}` : ''}`;
    $('#data-chip').title = dataset.data_start_date && dataset.data_end_date
      ? `行情区间 ${dataset.data_start_date} 至 ${dataset.data_end_date} · SHA-256 ${dataset.sha256 || health.source_hash}`
      : `数据文件 SHA-256 ${health.source_hash}`;
    state.horizons = config.future_horizons || state.horizons;
    state.ordinaryHorizons = [...state.horizons];
    state.chartSize = Number((config.chart_size || [64])[0]);
    state.priceBasis = config.price_basis || health.price_basis || 'raw';
    const availableModels = config.models || ['colproj'];
    state.availableModels = availableModels;
    $('#model-input').innerHTML = [
      '<option value="colproj">ColProj · 64D</option>',
      `<option value="cnn" ${availableModels.includes('cnn') ? '' : 'disabled'}>${availableModels.includes('cnn') ? 'CNN · 128D（实验版）' : 'CNN · 索引准备中'}</option>`,
    ].join('');
    $('#horizon-input').innerHTML = state.horizons.map((horizon) => `<option value="${horizon}">未来 ${horizon}D</option>`).join('');
    state.instruments = symbols.instruments || (symbols.symbols || []).map((symbol) => ({ symbol, name: symbol }));
    state.cnnSymbols = new Set(state.instruments.filter((item) => item.cnn_indexed).map((item) => item.symbol));
    renderSymbolOptions(false);
    setNotice(`已加载 ${symbols.total ?? state.instruments.length} 只股票，选择股票和交易日后执行检索。`);
  } catch (error) {
    $('#health-label').textContent = '数据服务异常';
    setNotice(error.message, 'error');
  }
}

async function runSearch(event) {
  event.preventDefault();
  if (!state.datesReady || !state.validDates.has($('#date-input').value) || state.searching) return;
  state.searching = true;
  const button = $('#search-button');
  updateSearchAvailability();
  const queryControls = ['#mode-input', '#symbol-input', '#date-input', '#model-input', '#topk-input', '#month-weight', '#week-weight', '#embargo-input'];
  queryControls.forEach((selector) => { $(selector).disabled = true; });
  button.textContent = '检索中…';
  const modelLabel = $('#model-input').value === 'cnn' ? 'CNN' : 'ColProj';
  clearResult();
  setNotice(`正在使用 ${modelLabel} ${isResearch() ? '检索已知完整5日标签的历史周度样本' : '扫描历史候选并计算未来收益'}。`);
  try {
    const result = await api('/api/retrieval/search', {
      method: 'POST',
      body: JSON.stringify({
        symbol: $('#symbol-input').value,
        date: $('#date-input').value,
        model: $('#model-input').value,
        mode: $('#mode-input').value,
        month_weight: Number($('#month-weight').value),
        week_weight: Number($('#week-weight').value),
        day_weight: 1,
        top_k: Number($('#topk-input').value),
        embargo_trading_days: Number($('#embargo-input').value),
      }),
    });
    state.result = result;
    renderQuery(result.query);
    renderResults(result);
    renderStats(Number($('#horizon-input').value));
    const perf = result.performance || {};
    const summary = perf.result_cache_hit
      ? `缓存命中 · ${result.matches.length} 个样本`
      : `${result.matches.length}/${perf.index_candidate_count ?? perf.candidate_count ?? '—'} 个候选 · 索引 ${perf.index_ms ?? perf.total_ms ?? '—'} ms`;
    setNotice(`${modelLabel} ${result.status === 'insufficient_eligible_matches' ? '合格历史样本不足' : '检索完成'}：${summary} · 请求 ${perf.request_ms ?? '—'} ms${isResearch() ? ' · 仅联调预览，非正式策略结论' : ''}`, result.status === 'insufficient_eligible_matches' ? 'error' : 'success');
  } catch (error) {
    setNotice(error.message, 'error');
  } finally {
    state.searching = false;
    queryControls.forEach((selector) => { $(selector).disabled = false; });
    $('#date-input').disabled = !state.datesReady;
    updateSearchAvailability();
    button.innerHTML = '开始检索 <span>→</span>';
  }
}

$('#symbol-input').addEventListener('change', () => {
  clearResult();
  updateModelAvailability();
  loadDates($('#symbol-input').value).catch((error) => setNotice(error.message, 'error'));
});
$('#mode-input').addEventListener('change', () => {
  updateModelAvailability();
  state.horizons = isResearch() ? [5] : [...state.ordinaryHorizons];
  $('#horizon-input').innerHTML = state.horizons.map((horizon) => `<option value="${horizon}">${isResearch() ? '交易 5D' : `未来 ${horizon}D`}</option>`).join('');
  $('.results-table thead tr').innerHTML = '<th>排名</th><th>样本</th><th>距离</th>' + state.horizons.map((horizon) => `<th>${isResearch() ? '交易 5D' : `未来 ${horizon}D`}</th>`).join('');
  $('.results-table').classList.toggle('research-table', isResearch());
  $('#research-status').hidden = !isResearch();
  $('#research-status').textContent = isResearch() ? `交易5D：下一交易日开盘至第5交易日收盘。${state.researchStatus.warnings.join(' ')}` : '';
  clearResult();
  loadDates($('#symbol-input').value, true).catch((error) => setNotice(error.message, 'error'));
});
$('#model-input').addEventListener('change', clearResult);
$('#date-input').addEventListener('change', () => {
  clearResult();
  updateSearchAvailability();
});
for (const selector of ['#month-weight', '#week-weight']) {
  $(selector).addEventListener('input', () => {
    updateWeights();
    clearResult();
  });
}
for (const selector of ['#topk-input', '#embargo-input']) {
  $(selector).addEventListener('change', clearResult);
}
$('#horizon-input').addEventListener('change', () => renderStats(Number($('#horizon-input').value)));
$('#search-form').addEventListener('submit', runSearch);
updateWeights();
bootstrap();
setInterval(async () => {
  try {
    const health = await api('/api/health');
    if (state.sourceHash && health.source_hash !== state.sourceHash) window.location.reload();
  } catch (_) {
    // The normal health state already reports persistent service failures.
  }
}, 60000);
