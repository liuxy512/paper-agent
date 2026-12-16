const byId = (id) => document.getElementById(id);
const state = { mode: 'offline', papers: [], turns: [], retrieval: '—', chunk_count: 0, comparison: null };
let activeTurn = null;
let selectedEvidence = null;
let tab = 'evidence';
let busy = false;
const selectedPapers = new Set();

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) throw requestError(response, result);
  return result;
}

function requestError(response, result) {
  const id = response.headers.get('X-Request-ID');
  const message = result.error || '工作台请求失败。';
  return new Error(id ? `${message} 请求 ID ${id}` : message);
}

function showError(id, message = '') {
  const target = byId(id);
  target.textContent = message;
  target.hidden = !message;
}

function setBusy(value) {
  busy = value;
  for (const id of ['send', 'question', 'connect-open', 'connect-submit', 'connect-close', 'reset', 'import-pdf', 'clear-scope',
    'compare-open', 'compare-close', 'compare-focus', 'compare-submit', 'text-open', 'text-close', 'text-submit',
    'source-title', 'source-text']) {
    byId(id).disabled = busy;
  }
  for (const button of document.querySelectorAll('.suggestions button')) button.disabled = busy;
  for (const checkbox of byId('papers').querySelectorAll('input')) checkbox.disabled = busy;
  for (const button of byId('papers').querySelectorAll('.paper-remove')) button.disabled = busy;
}

function pdfLink(paperId, page, text, className = '') {
  const link = element('a', className, text);
  link.href = `/api/pdf/${encodeURIComponent(paperId)}#page=${page}`;
  link.target = '_blank';
  link.rel = 'noopener';
  return link;
}

function paintRetrieval() {
  const tokenizer = { word: 'Jieba', domain: 'Jieba + 领域词典' }[state.tokenizer];
  byId('retrieval').textContent = tokenizer ? `${state.retrieval} · ${tokenizer}` : state.retrieval;
}

function updateState(snapshot) {
  Object.assign(state, snapshot);
  activeTurn = state.turns.at(-1)?.id ?? null;
  selectedEvidence = null;
  const online = state.mode === 'agent';
  const localModel = online && state.model_provider === 'ollama';
  byId('mode').textContent = localModel ? `本地 Agent · ${state.model}` : online ? 'DeepSeek Agent' : '离线摘录';
  byId('mode').classList.toggle('online', online);
  byId('connect-open').textContent = online && !localModel ? '更换 API Key' : '连接 DeepSeek';
  byId('connect-open').hidden = state.offline_only;
  byId('discovery-open').hidden = !state.academic_search;
  byId('research-open').hidden = !state.research_enabled;
  byId('compare-open').hidden = state.offline_only && !localModel;
  byId('composer-note').textContent = online ? 'Enter 发送 · Shift + Enter 换行'
    : state.offline_only ? '仅检索本地资料，展示原文和页码' : '离线模式显示本地检索片段 · 连接 DeepSeek 后可多轮问答';
  byId('paper-count').textContent = String(state.papers.length).padStart(2, '0');
  byId('chunk-count').textContent = `${state.chunk_count} 个已索引片段`;
  paintRetrieval();
  for (const id of selectedPapers) {
    if (!state.papers.some((paper) => paper.id === id)) selectedPapers.delete(id);
  }
  byId('papers').replaceChildren(...state.papers.map((paper) => {
    const li = element('li');
    const checkbox = element('input', 'paper-checkbox');
    checkbox.type = 'checkbox';
    checkbox.checked = selectedPapers.has(paper.id);
    checkbox.disabled = busy;
    checkbox.setAttribute('aria-label', `限定检索 ${paper.name}`);
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) selectedPapers.add(paper.id);
      else selectedPapers.delete(paper.id);
      paintScope();
    });
    const link = pdfLink(paper.id, 1, '');
    link.title = paper.title;
    const meta = element('span', 'paper-meta');
    meta.append(element('span', '', paper.name),
      element('span', 'muted', `${paper.page_count} 页 · ${paper.chunk_count} 个片段`));
    link.append(element('span', 'pdf-icon', 'PDF'), meta);
    const remove = element('button', 'plain-button paper-remove', '移出');
    remove.type = 'button';
    remove.disabled = busy;
    remove.setAttribute('aria-label', `移出 ${paper.name}`);
    remove.addEventListener('click', () => removePaper(paper));
    li.append(checkbox, link, remove);
    return li;
  }));
  paintScope();
  paintTurns();
  paintInspector();
}

function paintComparison(report) {
  byId('compare-result').hidden = !report;
  if (!report) return;
  const table = element('table');
  const header = table.createTHead().insertRow();
  for (const label of ['论文', ...report.columns.map((column) => column.label)]) {
    const cell = element('th', '', label);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = table.createTBody();
  let gaps = 0;
  let errors = 0;
  for (const paper of report.rows) {
    const row = body.insertRow();
    const name = element('th', 'compare-name');
    name.scope = 'row';
    name.append(pdfLink(paper.paper_id, 1, paper.name));
    row.append(name);
    for (const column of report.columns) {
      const { text, sources, missing, status } = paper.cells[column.key];
      const cell = row.insertCell();
      if (text) {
        const citations = element('div', 'compare-citations');
        const pages = [...new Set(sources.map((source) => source.page))].sort((a, b) => a - b);
        for (const page of pages) {
          citations.append(pdfLink(paper.paper_id, page, `PDF 第 ${page} 页`, 'page-link'));
        }
        cell.append(element('p', '', text), citations);
      } else {
        if (status === 'error') errors += 1;
        else gaps += 1;
        cell.append(element('strong', 'compare-gap', status === 'error' ? '处理失败' : '证据不足'),
          element('p', 'muted', missing));
      }
    }
  }
  const focus = report.focus ? ` · 重点：${report.focus}` : '';
  const failures = errors ? ` · ${errors} 项处理失败` : '';
  byId('compare-summary').textContent = `${report.rows.length} 篇论文 · ${gaps} 项证据不足${failures}${focus}`;
  byId('compare-export').href = `/api/comparisons/${report.id}.md`;
  byId('compare-table').replaceChildren(table);
  const verdict = byId('compare-verdict');
  verdict.hidden = !report.verdict;
  verdict.textContent = report.verdict?.text ?? '';

  const trace = byId('compare-trace');
  trace.hidden = !report.trace;
  const traceContent = byId('compare-trace-content');
  traceContent.replaceChildren();
  if (report.trace?.request_id) traceContent.append(element('p', 'muted', `请求 ID ${report.trace.request_id}`));
  if (report.trace?.usage) {
    const { model_calls, calls_with_usage, input_tokens, output_tokens } = report.trace.usage;
    const tokens = calls_with_usage ? ` · 输入 ${input_tokens} / 输出 ${output_tokens} Token（${calls_with_usage} 次有记录）` : '';
    traceContent.append(element('p', 'muted', `耗时 ${report.trace.elapsed_seconds}s · ${model_calls} 次模型调用${tokens}`));
  }
  for (const paper of report.trace?.papers ?? []) {
    const name = report.rows.find((row) => row.paper_id === paper.paper_id)?.name ?? paper.paper_id;
    const list = element('ul');
    const label = (field) => report.columns.find((column) => column.key === field)?.label ?? field;
    for (const search of paper.searches) {
      const phases = { retry: '补检', adjacent_pages: '相邻页补检' };
      const phase = phases[search.phase] ?? '初检';
      const item = element('li', '', `${phase} · ${label(search.field)} · ${search.english_query} · `);
      const pages = [...new Set(search.candidates.map((candidate) => candidate.page))];
      for (const page of pages) item.append(pdfLink(paper.paper_id, page, `第 ${page} 页`, 'page-link'));
      if (!pages.length) item.append('未召回片段');
      list.append(item);
    }
    for (const check of paper.checks) {
      for (const [field, reasons] of Object.entries(check.rejections)) {
        list.append(element('li', '', `${label(field)} · ${reasons.join('、')}`));
      }
    }
    const selected = new Set(Object.values(paper.selected).flat());
    const pages = [...new Set(paper.searches.flatMap((search) => search.candidates)
      .filter((candidate) => selected.has(candidate.chunk_id)).map((candidate) => candidate.page))].sort((a, b) => a - b);
    list.append(element('li', '', pages.length ? `采用证据 · 第 ${pages.join('、')} 页` : '采用证据 · 无'));
    traceContent.append(element('h4', '', name), list);
  }
}

function paintScope() {
  byId('scope').textContent = selectedPapers.size ? `仅检索所选 ${selectedPapers.size} 份资料` : '检索全部资料';
  byId('clear-scope').hidden = !selectedPapers.size;
}

function importStatus(message, error = false) {
  const status = byId('import-status');
  status.textContent = message;
  status.classList.toggle('error', error);
  status.hidden = false;
}

async function removePaper(paper) {
  if (busy || !window.confirm(`将「${paper.name}」移出知识库并归档？当前问答和对比记录会清空。`)) return;
  setBusy(true);
  try {
    updateState(await api('/api/remove', { paper_id: paper.id }));
    importStatus('已移出并归档');
  } catch (error) {
    importStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

async function importPdf(file) {
  if (!file || busy) return;
  if (!/\.pdf$/i.test(file.name) || !file.size || file.size > 30 * 1024 * 1024) {
    importStatus('请选择 30 MB 以内的 PDF。', true);
    return;
  }
  setBusy(true);
  importStatus(`正在解析和建立索引 · ${file.name}`);
  try {
    const response = await fetch('/api/import', {
      method: 'POST', headers: { 'Content-Type': 'application/pdf', 'X-PDF-Name': encodeURIComponent(file.name) },
      body: file,
    });
    const result = await response.json();
    if (!response.ok) throw requestError(response, result);
    updateState(result.state);
    const paper = state.papers.find((item) => item.id === result.paper_id);
    importStatus(result.duplicate ? `已在论文库 · ${paper.name}` : `可检索 · ${paper.name}`);
  } catch (error) {
    importStatus(error.message, true);
  } finally {
    setBusy(false);
  }
}

function appendAnswer(node, turn) {
  const citations = turn.trace.cited_ids;
  const parts = turn.answer.split(/(\[pdf-[0-9a-f]{12}-p\d+-(?:c\d+|v[0-9a-f]{16})\])/g);
  for (const part of parts) {
    const id = part.slice(1, -1);
    const index = citations.indexOf(id);
    if (index < 0) {
      node.append(document.createTextNode(part));
      continue;
    }
    const button = element('button', 'citation', `[${index + 1}]`);
    button.type = 'button';
    button.setAttribute('aria-label', `查看引用 ${index + 1}`);
    button.addEventListener('click', () => {
      activeTurn = turn.id;
      selectedEvidence = id;
      selectTab('evidence');
      const card = byId('inspector-content').querySelector('.selected');
      if (card) card.scrollIntoView({ block: 'nearest' });
    });
    node.append(button);
  }
}

function paintTurns() {
  byId('welcome').hidden = state.turns.length > 0;
  byId('turns').replaceChildren(...state.turns.map((turn) => {
    const card = element('article', 'turn');
    const answer = element('div', 'answer');
    const heading = element('div', 'answer-head');
    const inspect = element('button', 'plain-button', '查看此轮');
    inspect.type = 'button';
    inspect.addEventListener('click', () => {
      activeTurn = turn.id;
      selectedEvidence = null;
      selectTab('trace');
    });
    const actions = element('div', 'answer-actions');
    const note = element('a', 'plain-button note-link', '导出笔记');
    note.href = `/api/notes/${turn.id}.md`;
    note.download = `paper-note-${turn.id}.md`;
    actions.append(inspect, note);
    heading.append(element('strong', '', state.mode === 'agent' ? '论文 Agent' : '本地检索片段'), actions);
    const text = element('div', 'answer-text');
    appendAnswer(text, turn);
    answer.append(heading, text);
    card.append(element('p', 'question-bubble', turn.question), answer);
    return card;
  }));
}

function emptyCard(title, body) {
  const card = element('div', 'empty-card');
  card.append(element('strong', '', title), element('p', '', body));
  return card;
}

function evidenceCard(item, index) {
  const card = element('article', `evidence-card${selectedEvidence === item.chunk_id ? ' selected' : ''}`);
  const heading = element('header');
  heading.append(element('h3', '', `${index >= 0 ? `[${index + 1}] ` : ''}${item.source_file || item.title}`),
    pdfLink(item.paper_id, item.page, `PDF 第 ${item.page} 页 ↗`, 'page-link'));
  const details = element('details');
  details.open = selectedEvidence === item.chunk_id || index === 0;
  const label = item.kind === 'page_vision' ? '查看视觉模型读取结果' : '查看原文片段';
  details.append(element('summary', '', label), element('p', '', item.text));
  card.append(heading, element('p', 'muted', item.chunk_id), details);
  return card;
}

function traceCard(title, body, extra, warning = false) {
  const card = element('article', 'trace-card');
  const head = element('header');
  head.append(element('h3', '', title));
  if (warning) head.append(element('span', 'chip warning', '缺证据'));
  card.append(head);
  if (body) card.append(element('p', 'muted', body));
  if (extra) {
    const details = element('details');
    details.append(element('summary', '', '详细记录'), element('pre', '', JSON.stringify(extra, null, 2)));
    card.append(details);
  }
  return card;
}

function paintInspector() {
  const area = byId('inspector-content');
  const turn = state.turns.find((item) => item.id === activeTurn);
  byId('active-turn').textContent = turn ? `第 ${turn.id} 轮` : '等待提问';
  area.replaceChildren();
  if (!turn) {
    area.append(emptyCard(tab === 'trace' ? '暂无执行记录' : '暂无证据',
      tab === 'trace' ? '提问后会显示本轮执行的工具与耗时。' : '提交问题后，这里会显示论文片段。你也可以从答案里的引用跳转。'));
    return;
  }
  if (tab === 'evidence') {
    if (!turn.evidence.length) area.append(emptyCard('本轮无证据', '检索未返回可展示的论文片段。'));
    const citations = turn.trace.cited_ids;
    if (citations.length) area.append(element('p', 'trace-heading', '答案引用'));
    for (const item of turn.evidence.filter((hit) => citations.includes(hit.chunk_id))) {
      area.append(evidenceCard(item, citations.indexOf(item.chunk_id)));
    }
    const extra = turn.evidence.filter((hit) => !citations.includes(hit.chunk_id));
    if (extra.length) area.append(element('p', 'trace-heading', '其他检索片段'));
    for (const item of extra) area.append(evidenceCard(item, -1));
    return;
  }
  const trace = turn.trace;
  const statuses = { answered: '已回答', answered_with_gaps: '部分回答', answered_with_correction: '已纠正前提',
    insufficient_evidence: '证据不足', no_evidence: '未找到证据', model_error: '模型调用失败',
    invalid_answer: '输出校验失败', invalid_citations: '引用校验失败', outside_paper_scope: '超出所选论文范围' };
  const elapsed = trace.stages.reduce((sum, stage) => sum + stage.elapsed_ms, 0);
  area.append(traceCard(statuses[trace.status] || trace.status,
    `${trace.tool_calls.length} 次工具调用 · ${elapsed >= 1000 ? `${(elapsed / 1000).toFixed(2)} 秒` : `${elapsed.toFixed(1)} 毫秒`}`));
  if (trace.query_plan) {
    const plan = trace.query_plan;
    const names = plan.retrieval_scope.map((id) => state.papers.find((paper) => paper.id === id)?.name ?? id);
    const intents = { lookup: '论文问答', follow_up: '多轮追问', compare: '跨论文比较',
      figure: '图表核对', verify_attribution: '来源核对' };
    area.append(traceCard('Harness 查询计划',
      `${intents[plan.intent] ?? plan.intent} · ${plan.query} · ${names.join('、')}`,
      { user_question: turn.question, ...plan }));
  }
  if (trace.retry_query) {
    area.append(traceCard('Harness 补检', trace.retry_reason || '需要补充证据',
      { query: trace.retry_query, status: trace.retry_status, chunk_ids: trace.retry_retrieved_ids }));
  }
  if (trace.evidence_coverage.length) area.append(element('p', 'trace-heading', '逐篇证据覆盖'));
  for (const entry of trace.evidence_coverage) {
    const status = entry.status === 'supported' ? '有可用证据' : entry.missing_evidence;
    area.append(traceCard(entry.paper, `${status}${entry.supplemented ? ' · 已补查' : ''}`, entry, entry.status === 'missing'));
  }
  if (trace.tool_calls.length) area.append(element('p', 'trace-heading', '工具调用'));
  for (const [index, call] of trace.tool_calls.entries()) {
    const summary = call.error || call.args.query || (call.args.page ? `读取第 ${call.args.page} 页` : '');
    const source = { model: ` · 模型第 ${call.model_turn} 轮`, harness: ' · Harness',
      harness_retry: ' · Harness 补检', coverage: ' · 覆盖补检' };
    const protocol = call.mcp ? ' · MCP' : '';
    area.append(traceCard(`${String(index + 1).padStart(2, '0')}  ${call.name}${protocol}${source[call.origin] ?? ''}`, summary, call));
  }
  if (trace.agent_stop_reason) {
    const stops = { model_finished: '模型结束工具调用', model_turn_limit: '达到模型轮次上限',
      tool_call_limit: '达到工具次数上限' };
    area.append(element('p', 'muted', stops[trace.agent_stop_reason] ?? trace.agent_stop_reason));
  }
  area.append(traceCard('完整 trace', trace.request_id ? `请求 ID ${trace.request_id}` : '阶段耗时、会话信息和片段 ID', trace));
}

function selectTab(value) {
  tab = value;
  byId('evidence-tab').setAttribute('aria-selected', String(tab === 'evidence'));
  byId('trace-tab').setAttribute('aria-selected', String(tab === 'trace'));
  byId('inspector-content').setAttribute('aria-labelledby', `${tab}-tab`);
  paintInspector();
}

byId('evidence-tab').addEventListener('click', () => selectTab('evidence'));
byId('trace-tab').addEventListener('click', () => selectTab('trace'));
byId('import-pdf').addEventListener('click', () => byId('pdf-file').click());
byId('pdf-file').addEventListener('change', (event) => {
  importPdf(event.target.files[0]);
  event.target.value = '';
});
const discoveryDialog = byId('discovery-dialog');
byId('discovery-open').addEventListener('click', () => discoveryDialog.showModal());
byId('discovery-close').addEventListener('click', () => discoveryDialog.close());
const sourceNames = { arxiv: 'arXiv', openalex: 'OpenAlex' };
const discoveryStatus = byId('discovery-status');
const discoveryResults = byId('discovery-results');

const researchDialog = byId('research-dialog');
const researchList = byId('research-tasks');
const researchCancel = byId('research-cancel');
const researchReport = byId('research-report');
const researchStates = { queued: '排队', planning: '规划中', running: '执行中', completed: '已完成',
  partial: '部分完成', failed: '失败', cancelled: '已取消', budget_exhausted: '预算耗尽',
  insufficient: '证据不足', skipped: '已跳过', stopped: '已停止' };
const researchReasons = { cancel_requested: '已请求取消', model_call_limit: '达到模型请求上限',
  tool_call_limit: '达到工具调用上限', time_limit: '达到任务时限', source_changed: '所选资料已变化',
  dependency_not_completed: '依赖步骤未完成', incomplete_steps: '仍有未完成的子问题',
  insufficient_evidence: '没有可核对的证据', no_supported_results: '没有可核对的结果',
  missing_measurement_value: '结果缺少所要求的数值' };
const activeResearchStates = new Set(['queued', 'planning', 'running']);
let researchPoll = 0;
let researchView = 0;

function renderResearchTask(task) {
  const budget = task.budget;
  const status = researchStates[task.status] || task.status;
  const reason = researchReasons[task.reason] || task.reason;
  const usage = `模型 ${budget.model_calls}/${budget.limits.model_calls}，工具 ${budget.tool_calls}/${budget.limits.tool_calls}，${budget.elapsed_seconds} 秒`;
  byId('research-status').textContent = [status, reason, usage, task.plan_source === 'fallback' ? '使用备用计划' : ''].filter(Boolean).join(' · ');
  researchCancel.hidden = !activeResearchStates.has(task.status);
  researchCancel.disabled = task.cancel_requested;
  researchReport.hidden = activeResearchStates.has(task.status) || !task.steps.some((step) => step.evidence?.length);
  byId('research-submit').disabled = activeResearchStates.has(task.status);
  byId('research-steps').replaceChildren(...task.steps.map((step) => {
    const item = element('li', 'research-step');
    const title = step.retry_of ? `补查步骤 ${step.retry_of}` : `步骤 ${step.id}`;
    item.append(element('strong', '', `${title} · ${researchStates[step.status] || step.status}`),
      element('p', '', step.question));
    if (step.depends_on.length) item.append(element('p', 'muted', `依赖步骤 ${step.depends_on.join('、')}`));
    if (step.answer) item.append(element('p', 'research-answer', step.answer));
    if (step.missing_evidence || step.reason) item.append(element('p', 'muted',
      step.missing_evidence || researchReasons[step.reason] || step.reason));
    for (const citation of step.evidence || []) {
      const evidence = element('details', 'research-evidence');
      const text = `${citation.source_file || citation.title} · PDF 第 ${citation.page} 页`;
      const summary = element('summary', '', text);
      evidence.append(summary, pdfLink(citation.paper_id, citation.page, '打开原页'), element('p', 'muted', citation.text));
      item.append(evidence);
    }
    if (step.trace?.tool_calls.length) {
      const trace = element('details', 'research-evidence');
      trace.append(element('summary', '', `MCP 调用 ${step.trace.tool_calls.length} 次`));
      for (const call of step.trace.tool_calls) {
        trace.append(element('p', 'muted', [call.name, call.mcp?.method, call.error].filter(Boolean).join(' · ')));
      }
      item.append(trace);
    }
    return item;
  }));
}

function watchResearch(id) {
  clearTimeout(researchPoll);
  const view = ++researchView;
  const refresh = async () => {
    if (!researchDialog.open || view !== researchView) return;
    try {
      const task = await api(`/api/research/tasks/${id}`);
      if (!researchDialog.open || view !== researchView) return;
      renderResearchTask(task);
      if (activeResearchStates.has(task.status)) researchPoll = setTimeout(refresh, 1200);
    } catch (error) {
      if (view === researchView) showError('research-error', error.message);
    }
  };
  refresh();
}

const reportsDialog = byId('reports-dialog');
const reportList = byId('report-list');
const reportVersions = byId('report-versions');
const reportStatus = byId('report-status');
const reportFields = { method: '方法', task: '任务', dataset: '数据集', setting: '工况',
  protocol: '实验协议', metric: '指标', aggregation: '统计口径', value: '数值', unit: '单位' };
let openedReport = null;
let reportRequest = 0;

function reportCitation(item, text = item.label) {
  const link = element('a', 'page-link', text);
  link.href = item.pdf_url;
  link.target = '_blank';
  link.rel = 'noopener';
  return link;
}

function reportOption(value, text) {
  const option = element('option', '', text);
  option.value = value;
  return option;
}

function renderReport(report) {
  openedReport = report;
  const names = new Map(report.sources.map((paper) => [paper.paper_id, paper.filename]));
  const evidence = new Map(report.evidence.map((item) => [item.id, item]));
  byId('report-content').hidden = false;
  byId('report-heading').textContent = report.title;
  byId('report-note').textContent = report.note;
  const { citations, source_documents } = report.citation_validation;
  reportStatus.textContent = `v${report.version} · ${source_documents} 份论文 · ${citations} 条引用已核对来源`;
  const path = `/api/research/reports/${report.report_id}/versions/${report.version}`;
  byId('report-export-md').href = path + '/export.md';
  byId('report-export-json').href = path + '/export.json';
  byId('report-edit-title').value = report.title;
  byId('report-edit-note').value = '';
  byId('report-revise').hidden = reportVersions.options[0]?.value !== String(report.version);
  byId('report-findings').replaceChildren(...report.findings.map((row) => {
    const card = element('article', 'research-step');
    let answer = row.answer;
    for (const chunk of Object.keys(row.citations)) answer = answer.replaceAll(`[${chunk}]`, '');
    card.append(element('strong', '', row.question), element('p', 'research-answer', answer.trim()));
    for (const key of Object.values(row.citations)) {
      const item = evidence.get(key);
      card.append(reportCitation(item, `${item.label} · ${item.source_file} 第 ${item.page} 页`), ' ');
    }
    return card;
  }), ...report.gaps.map((gap) => element('p', 'muted', `缺证 · ${gap.question} · ${gap.reason}`)));
  byId('report-comparisons').replaceChildren(...report.profiles.map((profile) => {
    const card = element('details', 'research-step');
    card.append(element('summary', '', names.get(profile.paper_id)));
    for (const [key, label] of Object.entries(reportFields)) {
      const field = profile.fields[key];
      const entry = element('p', 'report-field', `${label} · ${field?.value || '缺证'} `);
      if (field) entry.append(reportCitation(evidence.get(field.evidence_id)));
      card.append(entry);
    }
    if (profile.notice) card.append(element('p', 'muted', profile.notice));
    return card;
  }), ...report.comparisons.map((pair) => {
    const difference = pair.difference === null ? '' : ` 左减右 ${pair.difference} ${pair.unit === '%' ? '个百分点' : pair.unit || ''}`;
    return element('p', 'muted', `${pair.papers.map((id) => names.get(id)).join(' / ')} · ${pair.reason}${difference}`);
  }));
  byId('report-evidence').replaceChildren(...report.evidence.map((item) => {
    const row = element('details', 'research-evidence');
    row.append(element('summary', '', `${item.label} · ${item.source_file} · PDF 第 ${item.page} 页`),
      reportCitation(item, '打开原页'), element('p', 'muted report-quote', item.text));
    return row;
  }));
}

async function loadReport(reportId = '', version = 0, reload = false) {
  const generation = ++reportRequest;
  showError('report-error');
  try {
    if (reload) {
      const { reports } = await api('/api/research/reports');
      if (generation !== reportRequest) return;
      reportList.replaceChildren(...reports.map((item) => reportOption(item.id, item.title)));
      if (reportId) reportList.value = reportId;
    }
    const selected = reportId || reportList.value;
    if (!selected) {
      reportVersions.replaceChildren();
      reportStatus.textContent = '还没有调研报告。可从已有引文的调研任务生成。';
      byId('report-content').hidden = true;
      return;
    }
    const base = `/api/research/reports/${selected}/versions`;
    const { versions } = await api(base);
    if (generation !== reportRequest) return;
    reportVersions.replaceChildren(...versions.map((item) => reportOption(item.version, `v${item.version}`)));
    reportVersions.value = version || versions[0].version;
    const result = await api(`${base}/${reportVersions.value}`);
    if (generation === reportRequest) renderReport(result);
  } catch (error) {
    if (generation === reportRequest) showError('report-error', error.message);
  }
}

byId('reports-open').addEventListener('click', () => {
  reportsDialog.showModal();
  loadReport('', 0, true);
});
byId('reports-close').addEventListener('click', () => reportsDialog.close());
reportsDialog.addEventListener('close', () => { ++reportRequest; });
reportList.addEventListener('change', () => loadReport(reportList.value));
reportVersions.addEventListener('change', () => loadReport(reportList.value, Number(reportVersions.value)));
researchReport.addEventListener('click', async () => {
  const id = researchList.value;
  if (!id) return;
  researchReport.disabled = true;
  showError('research-error');
  byId('research-status').textContent = '正在核对引文并归档报告…';
  try {
    const report = await api('/api/research/reports', { task_id: id });
    if (!researchDialog.open) return;
    researchDialog.close();
    reportsDialog.showModal();
    await loadReport(report.report_id, report.version, true);
  } catch (error) {
    watchResearch(id);
    showError('research-error', error.message);
  } finally {
    researchReport.disabled = false;
  }
});
byId('report-revise-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!openedReport) return;
  const submit = byId('report-revise-submit');
  const { report_id: id, version } = openedReport;
  submit.disabled = true;
  showError('report-error');
  try {
    const report = await api(`/api/research/reports/${id}/versions`, {
      base_version: version, title: byId('report-edit-title').value.trim(), note: byId('report-edit-note').value.trim(),
    });
    await loadReport(id, report.version, true);
  } catch (error) {
    showError('report-error', error.message);
  } finally {
    submit.disabled = false;
  }
});

async function reloadResearch(preferred = '') {
  const { tasks } = await api('/api/research/tasks');
  if (!researchDialog.open) return;
  researchList.replaceChildren(...tasks.map((task) => {
    const option = element('option', '', task.question);
    option.value = task.id;
    return option;
  }));
  researchList.disabled = !tasks.length;
  if (preferred) researchList.value = preferred;
  if (researchList.value) watchResearch(researchList.value);
}

byId('research-open').addEventListener('click', async () => {
  showError('research-error');
  byId('research-scope').textContent = selectedPapers.size ? `仅查已勾选的 ${selectedPapers.size} 份资料` : '检索当前知识库';
  byId('research-discovery').hidden = !state.academic_search;
  researchDialog.showModal();
  try { await reloadResearch(); } catch (error) { showError('research-error', error.message); }
});
byId('research-close').addEventListener('click', () => researchDialog.close());
byId('research-discovery').addEventListener('click', () => {
  researchDialog.close();
  discoveryDialog.showModal();
});
researchDialog.addEventListener('close', () => {
  ++researchView;
  clearTimeout(researchPoll);
});
researchList.addEventListener('change', () => {
  showError('research-error');
  if (researchList.value) watchResearch(researchList.value);
});
researchCancel.addEventListener('click', async () => {
  const id = researchList.value;
  if (!id) return;
  researchCancel.disabled = true;
  try {
    await api(`/api/research/tasks/${id}/cancel`, {});
    if (researchList.value === id) watchResearch(id);
  } catch (error) {
    researchCancel.disabled = false;
    showError('research-error', error.message);
  }
});
byId('research-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  showError('research-error');
  byId('research-submit').disabled = true;
  ++researchView;
  clearTimeout(researchPoll);
  try {
    const task = await api('/api/research/tasks', {
      question: byId('research-question').value.trim(),
      paper_ids: [...selectedPapers],
      limits: {
        model_calls: Number(byId('research-model-calls').value),
        tool_calls: Number(byId('research-tool-calls').value),
        seconds: Number(byId('research-seconds').value),
      },
    });
    renderResearchTask(task);
    await reloadResearch(task.id);
  } catch (error) {
    byId('research-submit').disabled = false;
    showError('research-error', error.message);
    if (researchList.value) watchResearch(researchList.value);
  }
});

function paintAcademicResults(papers) {
  discoveryResults.replaceChildren(...papers.map((paper) => {
    const item = element('li', 'discovery-paper');
    item.append(element('strong', '', paper.title));
    const info = [paper.year, paper.doi].filter(Boolean).join(' · ');
    if (info) item.append(element('p', 'muted', info));
    for (const edition of paper.editions || [paper]) {
      const row = element('div', 'discovery-actions');
      const link = element('a', 'plain-button', sourceNames[edition.source]);
      link.href = edition.landing_url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      row.append(link);
      if (edition.availability === 'metadata_only') {
        row.append(element('span', 'muted', '仅元数据'));
      } else {
        const label = edition.license ? `入库 PDF · ${edition.license.toUpperCase()}` : '核对许可并入库';
        const button = element('button', 'plain-button', label);
        button.type = 'button';
        button.addEventListener('click', async () => {
          button.disabled = true;
          showError('discovery-error');
          discoveryStatus.textContent = '正在核对来源并导入…';
          try {
            const result = await api('/api/discovery/import', { key: edition.key });
            updateState(result.state);
            discoveryStatus.replaceChildren(result.duplicate ? '知识库已有该论文。 ' : '论文已入库。 ',
              pdfLink(result.paper_id, 1, '打开 PDF'));
          } catch (error) {
            discoveryStatus.textContent = '';
            showError('discovery-error', error.message);
          } finally {
            button.disabled = false;
          }
        });
        row.append(button);
      }
      item.append(row);
    }
    return item;
  }));
}

byId('discovery-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  showError('discovery-error');
  discoveryStatus.textContent = '正在查询…';
  discoveryResults.replaceChildren();
  const form = event.currentTarget;
  const buttons = [...form.querySelectorAll('button')];
  buttons.forEach((button) => { button.disabled = true; });
  try {
    const query = byId('discovery-query').value.trim();
    if (event.submitter?.id === 'discovery-lookup') {
      const paper = await api('/api/discovery/lookup', { key: query });
      paintAcademicResults([paper]);
      discoveryStatus.textContent = '找到 1 条记录。';
    } else {
      const result = await api('/api/discovery/search', {
        query, english_query: byId('discovery-english').value.trim(), source: byId('discovery-source').value,
      });
      paintAcademicResults(result.results);
      const failures = Object.entries(result.sources).filter(([, value]) => value.error)
        .map(([name, value]) => `${sourceNames[name]} ${value.error}`);
      if (failures.length) showError('discovery-error', failures.join(' '));
      discoveryStatus.textContent = `找到 ${result.results.length} 条去重结果。${result.english_query ? ` 英文检索词 ${result.english_query}` : ''}`;
    }
  } catch (error) {
    discoveryStatus.textContent = '';
    showError('discovery-error', error.message);
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
});

const textDialog = byId('text-dialog');
byId('text-open').addEventListener('click', () => { showError('text-error'); textDialog.showModal(); });
byId('text-close').addEventListener('click', () => textDialog.close());
textDialog.addEventListener('cancel', (event) => { if (busy) event.preventDefault(); });
byId('text-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy) return;
  showError('text-error');
  setBusy(true);
  try {
    const result = await api('/api/text', { title: byId('source-title').value, text: byId('source-text').value });
    updateState(result.state);
    importStatus(result.duplicate ? '相同资料已在知识库' : '已添加到知识库');
    event.target.reset();
    textDialog.close();
  } catch (error) {
    showError('text-error', error.message);
  } finally {
    setBusy(false);
  }
});
const dropZone = byId('drop-zone');
dropZone.addEventListener('dragover', (event) => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  if (!busy) dropZone.classList.add('dragging');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragging'));
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
  if (!busy && event.dataTransfer.files.length > 1) importStatus('请每次导入一份 PDF。', true);
  else importPdf(event.dataTransfer.files[0]);
});
byId('clear-scope').addEventListener('click', () => {
  selectedPapers.clear();
  for (const checkbox of byId('papers').querySelectorAll('input')) checkbox.checked = false;
  paintScope();
});
const compareDialog = byId('compare-dialog');
byId('compare-open').addEventListener('click', () => {
  const count = selectedPapers.size || state.papers.length;
  byId('compare-scope').textContent = selectedPapers.size
    ? `将对比勾选的 ${count} 份资料。`
    : `将对比知识库中的全部 ${count} 份资料。每次可对比 2 至 8 份。`;
  showError('compare-error');
  paintComparison(state.comparison);
  compareDialog.showModal();
});
byId('compare-close').addEventListener('click', () => compareDialog.close());
compareDialog.addEventListener('cancel', (event) => {
  if (busy) event.preventDefault();
});
byId('compare-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (busy) return;
  if (state.mode !== 'agent') {
    showError('compare-error', '请先关闭此窗口，在工作台右上角连接 DeepSeek。');
    return;
  }
  showError('compare-error');
  const status = byId('compare-status');
  status.textContent = '正在逐篇检索和核对证据，缺项会自动补检一次…';
  status.hidden = false;
  setBusy(true);
  try {
    state.comparison = await api('/api/compare', {
      focus: byId('compare-focus').value.trim(), paper_ids: [...selectedPapers],
    });
    paintComparison(state.comparison);
  } catch (error) {
    showError('compare-error', error.message);
  } finally {
    status.hidden = true;
    setBusy(false);
  }
});
byId('question').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    byId('ask').requestSubmit();
  }
});
for (const button of document.querySelectorAll('.suggestions button')) {
  button.addEventListener('click', () => {
    byId('question').value = button.dataset.question;
    byId('question').focus();
  });
}
byId('ask').addEventListener('submit', async (event) => {
  event.preventDefault();
  const input = byId('question');
  const question = input.value.trim();
  if (!question || byId('send').disabled) return;
  showError('error');
  setBusy(true);
  byId('pending').hidden = false;
  try {
    const turn = await api('/api/ask', { question, paper_ids: [...selectedPapers] });
    state.turns = [...state.turns, turn].slice(-30);
    if (turn.trace.retrieval) {
      state.retrieval = turn.trace.retrieval;
      paintRetrieval();
    }
    activeTurn = turn.id;
    selectedEvidence = null;
    input.value = '';
    paintTurns();
    paintInspector();
    const scroll = byId('conversation');
    scroll.scrollTop = scroll.scrollHeight;
  } catch (error) {
    showError('error', error.message);
  } finally {
    byId('pending').hidden = true;
    setBusy(false);
    input.focus();
  }
});

byId('reset').addEventListener('click', async () => {
  setBusy(true);
  showError('error');
  try { updateState(await api('/api/reset', {})); }
  catch (error) { showError('error', error.message); }
  finally { setBusy(false); }
});

const dialog = byId('connect-dialog');
byId('connect-open').addEventListener('click', () => { showError('connect-error'); dialog.showModal(); });
byId('connect-close').addEventListener('click', () => dialog.close());
dialog.addEventListener('close', () => { byId('api-key').value = ''; });
byId('connect-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const keyField = byId('api-key');
  const key = keyField.value.trim();
  keyField.value = '';
  if (!key || byId('connect-submit').disabled) return;
  setBusy(true);
  showError('connect-error');
  byId('connect-submit').textContent = '正在验证和加载索引…';
  try {
    updateState(await api('/api/connect', { key }));
    dialog.close();
  } catch (error) {
    showError('connect-error', error.message);
    keyField.focus();
  } finally {
    byId('connect-submit').textContent = '验证并连接';
    setBusy(false);
  }
});

setBusy(true);
api('/api/state').then(updateState).catch((error) => {
  showError('error', error.message);
}).finally(() => setBusy(false));
