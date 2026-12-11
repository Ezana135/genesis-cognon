/* Actual stored records and dependencies. No simulated activity or legacy toy controls. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const NS = 'http://www.w3.org/2000/svg';
  const state = {snapshot: null, records: [], byId: new Map(), selected: null};
  const kindNames = {concept: 'Concept', relation: 'Relationship', cognon: 'Learned function', abstraction: 'Reusable program'};
  function node(tag, cls, text) {const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = String(text); return n;}
  function svg(tag, attrs = {}) {const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v)); return n;}
  function astName(ast) {
    if (!ast || typeof ast !== 'object') return String(ast ?? '');
    const op = String(ast.op || ast.type || '');
    if (op === 'VARIABLE' || op === 'VAR') return String(ast.name || ast.value || '?');
    if (op === 'CONSTANT' || op === 'CONST') return String(ast.value);
    // The canonical AST is always available in the detail pane; prefer the server's expression text.
    return op ? op + '(…)' : 'Executable expression';
  }
  function collect(snapshot) {
    const concepts = snapshot.concepts?.concepts || [];
    const labels = new Map(concepts.map(c => [c.concept_id, c.labels?.[0] || c.concept_id]));
    const records = [];
    for (const c of concepts) records.push({id: c.concept_id, kind: 'concept', title: (c.labels || []).join(' · ') || c.concept_id, raw: c, evidence: c.evidence_ids || [], dependencies: c.predictive_cognons || []});
    for (const r of snapshot.concepts?.relations || []) {
      if (r.active === false) continue;
      const obj = r.object_is_concept ? labels.get(r.object_value) || r.object_value : r.object_value;
      records.push({id: r.relation_id, kind: 'relation', title: `${labels.get(r.subject_id) || r.subject_id} · ${r.type} · ${obj}`, raw: r, evidence: r.evidence_ids || [], dependencies: [r.subject_id, ...(r.object_is_concept ? [r.object_value] : [])]});
    }
    for (const c of snapshot.mind?.cognons || snapshot.cognons || []) records.push({id: c.id || c.cognon_id, kind: 'cognon', title: c.function_str || c.applicability?.expr || astName(c.expression) || c.id, raw: c, evidence: c.supporting_evidence || c.evidence_ids || c.support_ids || [], dependencies: c.dependencies || []});
    for (const a of snapshot.mind?.library || []) records.push({id: a.id, kind: 'abstraction', title: a.name || a.display_name || a.expression_str || (typeof a.expression === 'string' ? a.expression : null) || a.id, raw: a, evidence: a.evidence_ids || a.supporting_evidence || [], dependencies: a.dependencies || []});
    return records.filter(r => r.id);
  }
  function renderCounts() {
    const counts = {concept: 0, relation: 0, cognon: 0, abstraction: 0};
    for (const r of state.records) counts[r.kind]++;
    $('counts').replaceChildren();
    for (const [kind, title] of [['concept', 'concepts'], ['relation', 'active relationships'], ['cognon', 'learned functions'], ['abstraction', 'reusable programs']]) {
      const box = node('span'); box.append(node('strong', '', counts[kind]), document.createTextNode(title)); $('counts').append(box);
    }
  }
  function renderList() {
    const query = $('recordSearch').value.trim().toLowerCase(), kind = $('recordKind').value;
    const records = state.records.filter(r => (kind === 'all' || r.kind === kind) && (!query || `${r.id} ${r.title} ${JSON.stringify(r.raw.applicability || '')}`.toLowerCase().includes(query)));
    const list = $('records'); list.replaceChildren();
    for (const r of records.slice(0, 250)) {
      const b = node('button', 'record-button'); b.type = 'button'; b.setAttribute('role', 'option'); b.setAttribute('aria-selected', String(r.id === state.selected)); b.dataset.recordId = r.id;
      b.append(node('span', 'record-name', r.title), node('span', 'record-type', `${kindNames[r.kind]} · ${r.evidence.length} evidence references`));
      b.addEventListener('click', () => selectRecord(r.id)); list.append(b);
    }
    if (!records.length) list.append(node('p', 'empty-list', 'No matching records.'));
    $('recordCount').textContent = `${Math.min(records.length, 250)} shown of ${records.length} matching records`;
  }
  function detailPair(dl, label, value) {if (value === undefined || value === null || value === '') return; dl.append(node('dt', '', label), node('dd', '', typeof value === 'object' ? JSON.stringify(value) : value));}
  function selectRecord(id) {
    const record = state.byId.get(id); if (!record) return;
    state.selected = id;
    for (const button of $('records').children) if (button.dataset) button.setAttribute('aria-selected', String(button.dataset.recordId === id));
    const panel = $('detail'); panel.replaceChildren(node('span', 'eyebrow', kindNames[record.kind]), node('h2', '', record.title));
    const r = record.raw, dl = node('dl');
    detailPair(dl, 'ID', record.id); detailPair(dl, 'Version', r.version); detailPair(dl, 'Origin', r.origin || r.provenance?.source); detailPair(dl, 'Status', r.status || (r.active === true ? 'active' : null)); detailPair(dl, 'Uncertainty', r.uncertainty_model || r.uncertainty); panel.append(dl);
    if (r.applicability || r.context) {panel.append(node('h3', '', 'Applies in this context'), node('p', '', typeof (r.applicability || r.context) === 'object' ? JSON.stringify(r.applicability || r.context, null, 2) : (r.applicability || r.context)));}
    if (record.dependencies.length) {
      panel.append(node('h3', '', 'Dependencies'));
      const deps = node('div');
      for (const dep of record.dependencies) {const id = typeof dep === 'string' ? dep : dep.id || dep.cognon_id; const other = state.byId.get(id); const b = node('button', 'dependency-link', other?.title || id); b.type = 'button'; b.disabled = !other; b.addEventListener('click', () => selectRecord(id)); deps.append(b);} panel.append(deps);
    }
    if (Array.isArray(r.source_ids) && r.source_ids.length) {
      panel.append(node('h3', '', 'Derived from these programs'));
      const sources = node('div');
      for (const id of r.source_ids) {const other = state.byId.get(id); const b = node('button', 'dependency-link', other?.title || id); b.type = 'button'; b.disabled = !other; b.addEventListener('click', () => selectRecord(id)); sources.append(b);}
      panel.append(sources);
    }
    panel.append(node('h3', '', 'Evidence references'), node('p', 'muted', record.evidence.length ? record.evidence.join('\n') : 'No evidence references are recorded for this object.'));
    const details = node('details'); details.append(node('summary', 'small muted', 'Full stored record'), node('pre', '', JSON.stringify(r, null, 2))); panel.append(details);
    drawGraph(record);
  }
  function drawGraph(record) {
    const graph = $('dependencyGraph'); graph.replaceChildren();
    const edges = [], neighborIds = new Set();
    for (const dep of record.dependencies) {const id = typeof dep === 'string' ? dep : dep.id || dep.cognon_id; if (id && id !== record.id) {neighborIds.add(id); edges.push({source: record.id, target: id});}}
    for (const other of state.records) {
      if (other.id === record.id) continue;
      if (other.dependencies.some(d => (typeof d === 'string' ? d : d.id || d.cognon_id) === record.id)) {neighborIds.add(other.id); edges.push({source: other.id, target: record.id});}
    }
    const ids = [...neighborIds].slice(0, 16);
    const points = new Map([[record.id, {x: 450, y: 160}]]);
    ids.forEach((id, i) => {const side = i % 2 ? 1 : -1; const onSide = Math.floor(i / 2); const count = Math.ceil((ids.length - (i % 2)) / 2); points.set(id, {x: 450 + side * 280, y: (onSide + 1) * (300 / (count + 1)) + 10});});
    for (const edge of edges) {const a = points.get(edge.source), b = points.get(edge.target); if (a && b) graph.append(svg('line', {x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: 'graph-edge'}));}
    for (const [id, point] of points) {
      const r = state.byId.get(id); const group = svg('g', {class: `graph-node${id === record.id ? ' selected' : ''}`, transform: `translate(${point.x},${point.y})`, role: 'button', tabindex: r ? 0 : -1, 'aria-label': r?.title || id});
      group.append(svg('circle', {r: id === record.id ? 10 : 6}));
      const label = svg('text', {x: 0, y: id === record.id ? 27 : 20, 'text-anchor': 'middle'}); label.textContent = String(r?.title || id).slice(0, 39); group.append(label);
      const title = svg('title'); title.textContent = r?.title || id; group.append(title);
      const activate = () => {if (r) selectRecord(id);}; group.addEventListener('click', activate); group.addEventListener('keydown', event => {if (['Enter', ' '].includes(event.key)) {event.preventDefault(); activate();}}); graph.append(group);
    }
    $('graphNote').textContent = `${ids.length} of ${neighborIds.size} direct neighbors shown. These are stored dependencies; positions do not represent activity.`;
  }
  async function refresh() {
    $('refreshButton').disabled = true; $('connectionText').textContent = 'Reading state…';
    try {
      const response = await fetch('/api/status', {cache: 'no-store', credentials: 'same-origin'});
      if (!response.ok) throw new Error(`Unable to load the runtime (${response.status}).`);
      const snapshot = await response.json(); state.snapshot = snapshot; state.records = collect(snapshot); state.byId = new Map(state.records.map(r => [r.id, r]));
      renderCounts(); renderList();
      if (state.selected && state.byId.has(state.selected)) selectRecord(state.selected);
      else if (state.records.length) selectRecord(state.records[0].id);
      else {state.selected = null; $('detail').replaceChildren(node('p', 'empty-list', 'No acquired records yet. Return to the conversation to teach an example.')); $('dependencyGraph').replaceChildren();}
      $('exportButton').disabled = false; $('connectionText').textContent = 'Snapshot loaded'; $('connection').dataset.state = 'ready'; $('notice').hidden = true;
      $('revisions').textContent = `Read ${new Date().toLocaleString()} · Engine ${snapshot.engine_revision || snapshot.ops?.engine_revision || 'not reported'} · Learner ${snapshot.learner_revision ?? snapshot.ops?.learner_revision ?? 'not reported'}. Record counts describe stored structure, not a cognitive score.`;
    } catch (error) {$('notice').textContent = error.message; $('notice').hidden = false; $('notice').classList.add('error'); $('connectionText').textContent = 'Unavailable'; $('connection').dataset.state = 'error';}
    finally {$('refreshButton').disabled = false;}
  }
  $('refreshButton').addEventListener('click', refresh); $('recordSearch').addEventListener('input', renderList); $('recordKind').addEventListener('change', renderList);
  $('exportButton').addEventListener('click', () => {
    if (!state.snapshot) return;
    const data = new Blob([JSON.stringify(state.snapshot, null, 2)], {type: 'application/json'}); const url = URL.createObjectURL(data); const link = document.createElement('a'); link.href = url; link.download = `genesis-snapshot-${new Date().toISOString().slice(0, 10)}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  refresh();
})();
