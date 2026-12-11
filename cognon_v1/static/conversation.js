/* Genesis conversation workspace. No remote scripts, model calls, or background jobs. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const history = $('history');
  const emptyState = $('emptyState');
  const input = $('input');
  const state = {
    mode: 'ask', busy: false, controller: null, capabilities: {}, health: {},
    memory: {concepts: [], relations: []}, seen: new Set(), image: null,
    imageUrl: null, camera: null, cameraToken: 0, recognition: null,
    recording: false, localVoice: null, audio: null, audioNodes: [], thumbnailUrls: new Set(),
  };
  // A stable UI session survives server restarts. Other clients remain distinct.
  let sessionId;
  try {
    sessionId = localStorage.getItem('genesis.conversation.session');
    if (!sessionId) {
      sessionId = 'web_' + (globalThis.crypto?.randomUUID?.() || `${Date.now()}_${Math.random().toString(16).slice(2)}`);
      localStorage.setItem('genesis.conversation.session', sessionId);
    }
  } catch (_) { sessionId = 'browser'; }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  function notice(text, isError = false) {
    $('notice').textContent = text;
    $('notice').classList.toggle('error', isError);
    $('notice').hidden = !text;
  }
  function formError(id, message) { $(id).textContent = message; $(id).hidden = !message; }
  function connection(label, status = 'ready') {
    $('connectionText').textContent = label;
    $('connection').dataset.state = status;
  }
  function nearBottom() { return history.scrollHeight - history.scrollTop - history.clientHeight < 85; }
  function scrollLatest(force = false) {
    if (force || nearBottom()) {
      history.scrollTop = history.scrollHeight;
      $('latestButton').hidden = true;
    } else $('latestButton').hidden = false;
  }
  function hideEmpty() { emptyState.hidden = true; }
  function setMode(mode) {
    state.mode = mode;
    for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
    const placeholders = {ask: 'Ask a question or share an example…', teach: 'Explain something or give an example to learn from…', correct: 'Tell Genesis which information should change…'};
    input.placeholder = placeholders[mode];
    $('modeHint').textContent = mode === 'correct' ? 'Corrections should change later answers.' : mode === 'teach' ? 'Your statement is recorded as supplied information.' : '';
  }
  function updateSend() { $('send').disabled = state.busy || !input.value.trim(); }
  function resizeInput() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; updateSend(); }
  function capability(name) {
    const c = state.capabilities[name];
    if (typeof c === 'boolean') return c;
    return !!(c && (c.available === true || c.supported === true || c.enabled === true));
  }
  function applyCapabilities() {
    const image = capability('image') || capability('images');
    for (const id of ['attachButton', 'emptyImageButton']) {
      $(id).disabled = !image;
      $(id).title = image ? 'Show or teach an image example' : 'The runtime has not enabled image observations.';
    }
    $('cameraButton').disabled = !image || !navigator.mediaDevices?.getUserMedia;
    $('cameraButton').title = image ? 'Take one snapshot; camera is off until you allow access.' : 'Image observations are not available.';
    $('researchButton').disabled = !capability('research');
    $('researchButton').title = capability('research') ? 'Read a public webpage by URL' : 'Public source retrieval is not available.';
    const teaching = capability('generic_teaching') || capability('interpretation_learning') || capability('teaching');
    for (const id of ['teachPhraseButton', 'emptyTeachButton']) {
      $(id).disabled = !teaching;
      $(id).title = teaching ? 'Confirm the meaning of your wording' : 'Confirmed-meaning teaching is not enabled by the runtime.';
    }
  }
  async function api(url, body, {signal, timeout = 25000} = {}) {
    const controller = new AbortController();
    const abort = () => controller.abort(signal?.reason);
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, {once: true});
    const timer = setTimeout(() => controller.abort('timeout'), timeout);
    try {
      const response = await fetch(url, {
        method: body === undefined ? 'GET' : 'POST',
        headers: body === undefined ? {} : {'Content-Type': 'application/json'},
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal, credentials: 'same-origin', cache: 'no-store',
      });
      let data;
      try { data = await response.json(); }
      catch (_) { throw new Error(`The runtime returned an unreadable response (${response.status}).`); }
      if (!response.ok) throw new Error(typeof data.error === 'string' ? data.error : `Request failed (${response.status}).`);
      return data;
    } catch (error) {
      if (controller.signal.aborted) {
        const e = new Error(controller.signal.reason === 'timeout' ? 'The response timed out. Work already sent may still finish. Refresh to check saved results.' : 'Stopped waiting in this browser. Work already sent may still finish. Refresh to check saved results.');
        e.name = 'RequestAborted'; throw e;
      }
      throw error;
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', abort);
    }
  }
  function timeLabel(timestamp) {
    if (!timestamp) return '';
    const date = new Date(timestamp);
    return Number.isNaN(date.valueOf()) ? '' : date.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
  }
  function addMessage(role, text, {timestamp, imageUrl, kind} = {}) {
    const pinned = nearBottom();
    hideEmpty();
    const article = element('article', `turn ${role}${kind ? ' ' + kind : ''}`);
    const speaker = element('div', 'speaker', role === 'user' ? 'YOU' : role === 'source' ? 'SOURCE' : role === 'system' ? 'WORKSPACE' : 'GENESIS');
    if (timestamp) speaker.append(element('time', '', timeLabel(timestamp)));
    article.append(speaker);
    const content = element('div', 'message-text', text);
    article.append(content);
    if (imageUrl) {
      const image = element('img', 'message-image'); image.src = imageUrl; image.alt = 'Image supplied in this conversation'; article.append(image);
    }
    history.append(article);
    if (pinned) scrollLatest(true); else $('latestButton').hidden = false;
    return article;
  }
  function evidenceDetails(turn, response) {
    const detail = {
      evidence_ids: response.evidence_ids || [], cognon_ids: response.cognon_ids || [],
      referenced_concepts: response.referenced_concepts || [],
      prediction_id: response.prediction_id || null,
      derivation: response.derivation || {},
      engine_revision: turn.engine_revision || null,
      learner_revision: turn.learner_revision || null,
    };
    if (!detail.evidence_ids.length && !detail.cognon_ids.length && !Object.keys(detail.derivation).length && !detail.engine_revision) return null;
    const details = element('details', 'answer-details');
    details.append(element('summary', '', 'Evidence and execution'));
    details.append(element('pre', '', JSON.stringify(detail, null, 2)));
    return details;
  }
  const uncertaintyNames = {
    missing: 'Needs information', missing_evidence: 'Needs evidence', unparsed: 'Wording not yet understood',
    ambiguous: 'Several interpretations', contradiction: 'Conflicting evidence',
    resource_stopped: 'Resource limit reached', unsupported_modality: 'Unsupported input',
  };
  function renderResponse(turn, {speak = false} = {}) {
    const response = turn.response || {};
    if (!response.text) return addMessage('system', 'The runtime returned no conversational response. Inspect the result before treating this as completed.', {kind: 'error-turn'});
    const article = addMessage('genesis', response.text, {timestamp: turn.event?.timestamp_ms});
    if (response.uncertainty) {
      const chip = element('span', 'uncertainty-chip', uncertaintyNames[response.uncertainty] || 'Uncertain');
      chip.title = String(response.uncertainty); article.insertBefore(chip, article.querySelector('.message-text'));
    }
    for (const action of response.proposed_actions || []) {
      if (action.kind === 'drawing' && Array.isArray(action.program)) renderDrawing(article, action.program);
      else if (action.kind === 'music' && action.sequence) renderMusic(article, action.sequence);
    }
    const source = turn.record || turn.event?.payload?.record;
    const sourceUrl = safeSourceLink(source?.url || response.derivation?.url);
    if (sourceUrl && (source || response.derivation?.path === 'public_source_reading')) {
      const link = element('a', 'text-link source-link', source?.title || 'Open source');
      link.href = sourceUrl; link.target = '_blank'; link.rel = 'noopener noreferrer'; article.append(link);
      const fixture = (turn.mode || response.derivation?.mode) === 'fixture';
      article.append(element('p', 'muted small', `${fixture ? 'Local fixture' : 'Source-reported claim'} · not independently verified`));
    }
    const details = evidenceDetails(turn, response); if (details) article.append(details);
    const actions = element('div', 'message-actions');
    const correct = element('button', '', 'Correct'); correct.type = 'button'; correct.addEventListener('click', () => {setMode('correct'); input.focus();});
    const copy = element('button', '', 'Copy'); copy.type = 'button'; copy.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(response.text); copy.textContent = 'Copied'; }
      catch (_) { notice('Clipboard access is unavailable. You can select and copy the message.'); }
    });
    actions.append(correct, copy); article.append(actions);
    if (speak && $('speakReplies').checked) speakText(response.text);
    return article;
  }
  function eventLabel(event) {
    const p = event?.payload || {};
    if (typeof p.text === 'string') return p.text;
    if (event?.modality === 'VISION' || p.kind === 'image' || p.kind === 'object_episode') {
      const label = p.teach_label || (p.phase === 'TEACH' ? p.label : null);
      return label ? `Image example: ${label}` : 'Image supplied';
    }
    if (p.query || p.url) return `Read source: ${p.query || p.url}`;
    return event?.modality ? `${event.modality.toLowerCase()} observation` : '';
  }
  function renderHistory(turns) {
    for (const url of state.thumbnailUrls) URL.revokeObjectURL(url);
    state.thumbnailUrls.clear();
    history.replaceChildren(emptyState); emptyState.hidden = false; state.seen.clear();
    for (const turn of turns || []) {
      if (!turn || !turn.response) continue;
      const id = turn.event?.event_id || turn.response?.response_id;
      if (id && state.seen.has(id)) continue;
      const text = eventLabel(turn.event); if (text) addMessage('user', text, {timestamp: turn.event?.timestamp_ms});
      renderResponse(turn);
      if (id) state.seen.add(id);
    }
    scrollLatest(true);
  }
  function renderBriefing(status) {
    const brief = status?.briefing || {};
    const now = $('briefNow');
    const summary = $('briefSummary');
    const knowing = $('briefKnowing');
    const counts = $('briefCounts');
    if (now) now.textContent = brief.now || 'Listening';
    if (summary) summary.textContent = brief.summary || 'Nothing taught yet.';
    if (knowing) {
      const lines = Array.isArray(brief.knowing) && brief.knowing.length
        ? brief.knowing
        : (brief.recent_relations || []);
      knowing.replaceChildren();
      for (const line of lines.slice(0, 12)) knowing.append(element('li', '', line));
    }
    if (counts) {
      const c = brief.counts || {};
      const gaps = (brief.gaps || []).length;
      counts.textContent = [
        `${c.concepts || 0} concepts`,
        `${c.relations || 0} relations`,
        `${c.cognons || 0} laws`,
        gaps ? `${gaps} open gaps` : null,
      ].filter(Boolean).join(' · ');
    }
    try { if (window.MindViz) window.MindViz.apply(status); } catch (_) {}
  }
  async function refreshStatus() {
    try {
      const [health, status] = await Promise.all([
        api('/api/health', undefined, {timeout: 10000}),
        api('/api/status', undefined, {timeout: 10000}),
      ]);
      state.health = health;
      state.status = status;
      renderBriefing(status);
      const h = state.health;
      const stopped = h.paused || h.accepting_work === false || h.resources?.accepting_work === false;
      if (!state.busy) connection(stopped ? (h.paused ? 'Paused' : 'Stopped') : 'Connected', stopped ? 'error' : 'ready');
      if (stopped) notice(h.stop_reason || h.resources?.stop_reason || 'The runtime is paused and is not accepting new work.', true);
      if (!state.busy) $('activity').textContent = stopped ? 'Runtime is not accepting new work' : 'Ready · saved on this server';
    } catch (_) {
      if (!state.busy) {connection('Unavailable', 'error'); $('activity').textContent = 'Cannot reach the runtime · try Refresh';}
    }
  }
  async function refreshAll() {
    if (state.busy) return;
    $('refreshButton').disabled = true;
    try {
      const results = await Promise.allSettled([api('/api/memory'), api('/api/capabilities')]);
      if (results[0].status === 'fulfilled') {
        state.memory = results[0].value;
        if (!state.busy) renderHistory(state.memory.chat_history || []);
        if ($('memoryDialog').open) renderMemory();
      } else notice(`Unable to load saved conversation: ${results[0].reason.message}`, true);
      state.capabilities = results[1].status === 'fulfilled' ? results[1].value : {};
      applyCapabilities();
      await refreshStatus();
    } finally { $('refreshButton').disabled = false; }
  }
  async function performAction(userText, makeRequest, {imageUrl = null, role = 'genesis'} = {}) {
    if (state.busy) return false;
    state.busy = true; updateSend(); notice('');
    state.controller = new AbortController();
    $('stopWaiting').hidden = false;
    connection('Processing', 'busy'); $('activity').textContent = 'Processing your message…';
    const userArticle = addMessage('user', userText, {timestamp: Date.now(), imageUrl});
    const pending = addMessage('genesis', 'Working on this request…', {kind: 'pending-turn'});
    pending.setAttribute('aria-busy', 'true');
    scrollLatest(true);
    const started = performance.now();
    try {
      const result = await makeRequest(state.controller.signal);
      pending.remove();
      if (result.event?.event_id) state.seen.add(result.event.event_id);
      if (result.response?.text) renderResponse(result, {speak: true});
      else if (role === 'source') renderSourceResult(result);
      else throw new Error(result.error || 'The runtime did not return a response. The operation is not confirmed.');
      userArticle.dataset.saved = 'true';
      $('activity').textContent = `Response received · ${((performance.now() - started) / 1000).toFixed(1)} s`;
      connection('Connected');
      scrollLatest(true);
      try { state.status = await api('/api/status', undefined, {timeout: 8000}); renderBriefing(state.status); } catch (_) {}
      return true;
    } catch (error) {
      pending.remove();
      addMessage('system', error.message || 'The request failed.', {kind: 'error-turn'});
      notice('This operation is not confirmed. Refresh saved history before resending to avoid duplicate teaching.', true);
      connection(error.name === 'RequestAborted' ? 'Check saved result' : 'Request failed', 'error');
      $('activity').textContent = 'Result not confirmed';
      return false;
    } finally {
      state.busy = false; state.controller = null; $('stopWaiting').hidden = true; updateSend();
    }
  }
  async function sendMessage() {
    const text = input.value.trim(); if (!text || state.busy) return;
    const mode = state.mode;
    input.value = ''; resizeInput();
    const endpoint = mode === 'correct' ? '/api/correct' : mode === 'teach' ? '/api/teach' : '/api/interact';
    const ok = await performAction(text, signal => api(endpoint, {text, session_id: sessionId, modality: 'TEXT', source_id: 'founder'}, {signal}));
    if (!ok && !input.value) {input.value = text; resizeInput();}
    input.focus();
  }
  function showDialog(id) { if (!$(id).open) $(id).showModal(); }
  function openTeach() {
    if (state.busy || $('teachPhraseButton').disabled) return;
    formError('teachError', ''); $('teachUtterance').value = input.value;
    showDialog('teachDialog'); $('teachUtterance').focus();
  }
  $('teachForm').addEventListener('submit', async event => {
    event.preventDefault();
    const text = $('teachUtterance').value.trim();
    const meaning = {kind: $('teachKind').value, relation: $('teachRelation').value, subject: $('teachSubject').value.trim(), obj: $('teachObject').value.trim() || null};
    if (!text || !meaning.subject || (meaning.kind === 'teach' && !meaning.obj)) {
      formError('teachError', 'Add the phrase, subject, and the value of the statement.'); return;
    }
    $('teachDialog').close();
    const ok = await performAction(text, signal => api('/api/ops/teach', {text, confirmed_meaning: meaning, session_id: sessionId}, {signal}));
    if (ok) {input.value = ''; resizeInput();}
  });

  async function loadMemory() {
    showDialog('memoryDialog'); $('memoryContent').replaceChildren(element('p', 'empty-list', 'Loading saved knowledge…'));
    try { state.memory = await api('/api/memory'); renderMemory(); }
    catch (error) { $('memoryContent').replaceChildren(element('p', 'empty-list', error.message)); }
  }
  const relationWords = {IS_A: 'is a', LOCATED_IN: 'is in', USED_FOR: 'is used for', OWNED_BY: 'belongs to', HAS_PROPERTY: 'has property', PART_OF: 'is part of', CAUSES: 'causes', REQUIRES: 'requires', ENABLES: 'enables', CAN: 'can', BEFORE: 'comes before', SAME_AS: 'is the same as', DIFFERENT_FROM: 'differs from', NAMED: 'is named', HAS_LABEL: 'has label'};
  function renderMemory() {
    const concepts = state.memory.concepts || [];
    const labels = new Map(concepts.map(c => [c.concept_id, c.labels?.[0] || c.concept_id]));
    const query = $('memorySearch').value.trim().toLowerCase();
    const relations = (state.memory.relations || []).filter(r => r.active !== false && !['NAMED', 'HAS_LABEL'].includes(r.type));
    const list = $('memoryContent'); list.replaceChildren();
    let shown = 0;
    for (const r of relations.slice().reverse()) {
      const subject = labels.get(r.subject_id) || r.subject_id;
      const object = r.object_is_concept ? labels.get(r.object_value) || r.object_value : r.object_value;
      const text = `${subject} ${relationWords[r.type] || r.type} ${object}`;
      if (query && !text.toLowerCase().includes(query) && !JSON.stringify(r.provenance || {}).toLowerCase().includes(query)) continue;
      const card = element('article', 'memory-card'); card.append(element('h3', '', text));
      const provenance = r.provenance || {};
      const origin = provenance.url || safeSourceLink(provenance.source) ? 'From a source · not independently verified' : 'Recorded from supplied evidence';
      card.append(element('p', 'memory-origin', origin));
      if (r.context) card.append(element('p', 'memory-origin', `Context: ${r.context}`));
      const details = element('details'); details.append(element('summary', '', 'Evidence')); details.append(element('pre', '', JSON.stringify({id: r.relation_id, evidence_ids: r.evidence_ids, provenance, uncertainty: r.uncertainty}, null, 2))); card.append(details); list.append(card); shown++;
      if (shown >= 150) break;
    }
    if (!shown) list.append(element('p', 'empty-list', query ? 'No matching saved relationships.' : 'No saved relationships yet. Teach something in the conversation.'));
    $('memorySummary').textContent = `${shown} shown · ${relations.length} active relationships · ${concepts.length} named concepts`;
  }

  function chooseImage() { if (!state.busy && !$('attachButton').disabled) $('imageInput').click(); }
  async function prepareImage(file) {
    if (!file) return;
    const allowed = ['image/png', 'image/jpeg', 'image/webp'];
    const maxBytes = state.capabilities.image?.max_bytes || 5 * 1024 * 1024;
    if (!allowed.includes(file.type)) {notice('Choose a PNG, JPEG, or WebP image.', true); return;}
    if (file.size > maxBytes) {notice(`This image is too large. Choose one under ${(maxBytes / 1024 / 1024).toFixed(0)} MB.`, true); return;}
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
    state.image = file; state.imageUrl = URL.createObjectURL(file);
    $('imagePreview').src = state.imageUrl; $('imageLabel').value = '';
    $('imageMeta').textContent = `${file.name || 'Camera snapshot'} · ${(file.size / 1024).toFixed(0)} KB`;
    formError('imageError', ''); showDialog('imageDialog');
  }
  function fileBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader(); reader.onload = () => resolve(String(reader.result).split(',')[1]); reader.onerror = () => reject(new Error('Could not read the image.')); reader.readAsDataURL(file);
    });
  }
  async function imageThumbnail(file) {
    // Retain a bounded preview, rather than keeping every full-resolution upload decoded.
    const bitmap = await createImageBitmap(file);
    try {
      const scale = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .78));
      if (!blob) return null;
      const url = URL.createObjectURL(blob); state.thumbnailUrls.add(url); return url;
    } finally { bitmap.close(); }
  }
  $('imageForm').addEventListener('submit', async event => {
    event.preventDefault(); if (!state.image || state.busy) return;
    const file = state.image, label = $('imageLabel').value.trim();
    let data;
    try {data = await fileBase64(file);} catch (error) {formError('imageError', error.message); return;}
    $('imageDialog').close();
    // A thumbnail gets its own URL so closing/replacing the preview cannot break it.
    let thumb = null;
    try { thumb = await imageThumbnail(file); } catch (_) { /* The validated server channel decides whether this image is usable. */ }
    const payload = {kind: 'image', data_base64: data, mime_type: file.type}; if (label) payload.teach_label = label;
    await performAction(label ? `Image example: ${label}` : `Image: ${file.name || 'camera snapshot'}`, signal => api('/api/observe', {payload, session_id: sessionId}, {signal}), {imageUrl: thumb});
    state.image = null;
    if (state.imageUrl) {URL.revokeObjectURL(state.imageUrl); state.imageUrl = null;}
  });
  function stopCamera() {
    state.cameraToken++;
    if (state.camera) state.camera.getTracks().forEach(track => track.stop());
    state.camera = null; $('cameraPreview').srcObject = null; $('captureButton').disabled = true;
  }
  async function startCamera() {
    if (state.busy || $('cameraButton').disabled) return;
    showDialog('cameraDialog'); $('cameraStatus').textContent = 'Waiting for camera permission. No frames are sent automatically.';
    const token = ++state.cameraToken;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 640}, height: {ideal: 480}}, audio: false});
      if (token !== state.cameraToken || !$('cameraDialog').open) {stream.getTracks().forEach(t => t.stop()); return;}
      state.camera = stream; $('cameraPreview').srcObject = stream;
      await $('cameraPreview').play();
      $('captureButton').disabled = false; $('cameraStatus').textContent = 'Camera is on. Take one snapshot, review it, then choose whether to send it.';
    } catch (error) {stopCamera(); $('cameraStatus').textContent = `Camera unavailable: ${error.message}`;}
  }
  $('captureButton').addEventListener('click', () => {
    const video = $('cameraPreview'); if (!state.camera || !video.videoWidth) return;
    const canvas = document.createElement('canvas'); canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      $('cameraDialog').close(); stopCamera();
      if (blob) prepareImage(new File([blob], 'camera-snapshot.jpg', {type: 'image/jpeg'}));
    }, 'image/jpeg', .86);
  });
  $('cameraDialog').addEventListener('close', stopCamera);

  $('researchForm').addEventListener('submit', async event => {
    event.preventDefault(); const raw = $('sourceUrl').value.trim();
    let url; try {url = new URL(raw); if (!['http:', 'https:'].includes(url.protocol)) throw new Error('unsupported');}
    catch (_) {formError('researchError', 'Enter a complete http:// or https:// webpage URL.'); return;}
    $('researchDialog').close();
    await performAction(`Read source: ${url.href}`, signal => api('/api/research', {query: url.href, allow_network: true, session_id: sessionId}, {signal}), {role: 'source'});
  });
  function safeSourceLink(url) {
    try {const parsed = new URL(url); return ['http:', 'https:'].includes(parsed.protocol) && !parsed.username && !parsed.password ? parsed.href : null;} catch (_) {return null;}
  }
  function renderSourceResult(result) {
    if (result.status !== 'ok' || !result.record) throw new Error(result.error || result.reason || 'The source was not retrieved.');
    const rec = result.record;
    const article = addMessage('source', rec.relevant_passage || rec.title || 'A source record was returned.');
    const url = safeSourceLink(rec.url || result.url);
    if (url) {const link = element('a', 'text-link source-link', rec.title || url); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer'; article.append(link);}
    article.append(element('p', 'muted small', 'Source-reported claim · not independently verified'));
  }

  // Creation output is rendered only from declared operations; no eval/HTML/code execution.
  function finite(value, fallback = 0, min = -4000, max = 4000) {const x = Number(value); return Number.isFinite(x) ? Math.max(min, Math.min(max, x)) : fallback;}
  function renderDrawing(article, program) {
    const box = element('section', 'artifact'); const heading = element('div', 'artifact-heading', 'Drawing');
    const canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 480; canvas.setAttribute('aria-label', 'Drawing rendered from the returned program');
    const ctx = canvas.getContext('2d'); ctx.fillStyle = '#fffefa'; ctx.fillRect(0, 0, 640, 480); ctx.fillStyle = '#315f48'; ctx.strokeStyle = '#315f48';
    let unsupported = 0;
    for (const op of program.slice(0, 500)) {
      if (!op || typeof op !== 'object') continue;
      switch (String(op.op || '').toLowerCase()) {
        case 'colour': case 'color': {const color = String(op.value || ''); if (/^#[\da-f]{3,8}$/i.test(color)) {ctx.fillStyle = color; ctx.strokeStyle = color;} break;}
        case 'circle': ctx.beginPath(); ctx.arc(finite(op.cx), finite(op.cy), finite(op.r, 1, 0, 1000), 0, Math.PI * 2); ctx.fill(); break;
        case 'rectangle': case 'rect': ctx.fillRect(finite(op.x), finite(op.y), finite(op.w), finite(op.h)); break;
        case 'line': ctx.beginPath(); ctx.moveTo(finite(op.x1), finite(op.y1)); ctx.lineTo(finite(op.x2), finite(op.y2)); ctx.lineWidth = finite(op.width, 2, .1, 30); ctx.stroke(); break;
        case 'text': ctx.font = '12px system-ui'; ctx.fillText(String(op.value || '').slice(0, 200), finite(op.x), finite(op.y)); break;
        default: unsupported++;
      }
    }
    const save = element('button', '', 'Save image'); save.type = 'button'; save.addEventListener('click', () => {const link = document.createElement('a'); link.download = 'genesis-drawing.png'; link.href = canvas.toDataURL('image/png'); link.click();}); heading.append(save); box.append(heading, canvas);
    if (unsupported || program.length > 500) box.append(element('p', '', 'Some returned operations could not be rendered within the drawing limit.'));
    article.append(box);
  }
  function stopAudio() {
    globalThis.speechSynthesis?.cancel();
    for (const node of state.audioNodes) {try {node.stop(); node.disconnect();} catch (_) {}}
    state.audioNodes = [];
    if (state.audio) {state.audio.close().catch(() => {}); state.audio = null;}
    $('stopSpeechButton').hidden = true;
  }
  function renderMusic(article, sequence) {
    const box = element('section', 'artifact'); const heading = element('div', 'artifact-heading', 'Music');
    const play = element('button', '', 'Play'); play.type = 'button';
    play.addEventListener('click', async () => {
      stopAudio();
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) {notice('Audio playback is unavailable in this browser.'); return;}
      const context = new AudioContext(); state.audio = context; await context.resume();
      let t = context.currentTime + .05;
      const tempo = finite(sequence.tempo, 100, 30, 240);
      for (const note of (sequence.notes || []).slice(0, 128)) {
        const duration = note.duration !== undefined ? finite(note.duration, .25, .04, 4) : finite(note.beats, 1, .05, 8) * 60 / tempo;
        let pitch = finite(note.pitch, 0, 0, 127);
        if (typeof note.pitch === 'string') {
          const match = /^([A-G])([#b]?)(-?\d)$/.exec(note.pitch);
          if (match) pitch = ({C:0,D:2,E:4,F:5,G:7,A:9,B:11}[match[1]]) + (match[2] === '#' ? 1 : match[2] === 'b' ? -1 : 0) + (Number(match[3]) + 1) * 12;
        }
        if (pitch > 0) {
          const oscillator = context.createOscillator(), gain = context.createGain();
          oscillator.frequency.value = 440 * Math.pow(2, (pitch - 69) / 12); oscillator.type = 'sine';
          const level = finite(note.amplitude, .15, 0, .25);
          gain.gain.setValueAtTime(0, t); gain.gain.linearRampToValueAtTime(level, t + .02); gain.gain.linearRampToValueAtTime(0, t + duration);
          oscillator.connect(gain).connect(context.destination); oscillator.start(t); oscillator.stop(t + duration + .03); state.audioNodes.push(oscillator);
        }
        t += duration; if (t - context.currentTime > 40) break;
      }
      $('stopSpeechButton').hidden = false;
    });
    const stop = element('button', '', 'Stop'); stop.type = 'button'; stop.addEventListener('click', stopAudio);
    heading.append(play, stop); box.append(heading, element('p', '', `${(sequence.notes || []).length} returned notes · playback starts only when you press Play`)); article.append(box);
  }
  function refreshVoices() {
    state.localVoice = globalThis.speechSynthesis?.getVoices().find(v => v.localService && /^en/i.test(v.lang)) || globalThis.speechSynthesis?.getVoices().find(v => v.localService) || null;
    $('speakReplies').disabled = !state.localVoice;
    $('speakReplies').title = state.localVoice ? `Local voice: ${state.localVoice.name}` : 'No local speech voice is available.';
    if (!state.localVoice) $('speakReplies').checked = false;
  }
  function speakText(text) {
    if (!state.localVoice || !window.SpeechSynthesisUtterance) return;
    stopAudio(); const utterance = new SpeechSynthesisUtterance(String(text).slice(0, 8000)); utterance.voice = state.localVoice;
    utterance.onend = utterance.onerror = () => {$('stopSpeechButton').hidden = true;};
    $('stopSpeechButton').hidden = false; speechSynthesis.speak(utterance);
  }
  async function setupDictation() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {$('micButton').title = 'This browser does not offer local dictation.'; return;}
    try {
      const recognition = new SpeechRecognition();
      if (!('processLocally' in recognition) || typeof SpeechRecognition.available !== 'function') {
        $('micButton').title = 'Local-only dictation is unavailable. Remote speech services are not enabled.'; return;
      }
      const available = await SpeechRecognition.available({langs: ['en-US'], processLocally: true});
      if (available !== 'available') {$('micButton').title = 'Install an English local speech pack in your browser to use dictation.'; return;}
      recognition.processLocally = true; recognition.lang = 'en-US'; recognition.interimResults = false; recognition.continuous = false;
      recognition.onresult = event => {
        const words = Array.from(event.results).map(r => r[0]?.transcript || '').join(' ');
        input.value += (input.value ? ' ' : '') + words; resizeInput();
        if (!state.busy) $('activity').textContent = 'Dictated text is ready to review and send';
      };
      recognition.onerror = event => {notice(`Dictation stopped: ${event.error}.`, true);};
      recognition.onend = () => {state.recording = false; $('micButton').setAttribute('aria-pressed', 'false'); $('micButton').textContent = 'Dictate';};
      state.recognition = recognition; $('micButton').disabled = false; $('micButton').title = 'Dictate locally; review the text before sending.';
    } catch (_) {$('micButton').title = 'Local dictation could not be initialized.';}
  }
  $('micButton').addEventListener('click', () => {
    if (!state.recognition || state.busy) return;
    if (state.recording) state.recognition.stop();
    else {try {state.recognition.start(); state.recording = true; $('micButton').textContent = 'Stop dictation'; $('micButton').setAttribute('aria-pressed', 'true');} catch (error) {notice(error.message, true);}}
  });
  $('stopSpeechButton').addEventListener('click', stopAudio);
  $('messageForm').addEventListener('submit', event => {event.preventDefault(); sendMessage();});
  input.addEventListener('input', resizeInput);
  input.addEventListener('keydown', event => {if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {event.preventDefault(); sendMessage();}});
  for (const button of document.querySelectorAll('[data-mode]')) button.addEventListener('click', () => {setMode(button.dataset.mode); input.focus();});
  for (const button of document.querySelectorAll('[data-starter]')) button.addEventListener('click', () => {input.value = button.dataset.starter; resizeInput(); input.focus();});
  for (const button of document.querySelectorAll('[data-close]')) button.addEventListener('click', () => $(button.dataset.close).close());
  $('latestButton').addEventListener('click', () => scrollLatest(true));
  history.addEventListener('scroll', () => {if (nearBottom()) $('latestButton').hidden = true;});
  $('refreshButton').addEventListener('click', refreshAll);
  const clearBtn = $('clearChatButton');
  if (clearBtn) clearBtn.addEventListener('click', async () => {
    try {
      await api('/api/clear_thread', {});
    } catch (_) { /* local clear still proceeds */ }
    try {
      sessionId = 'web_' + (globalThis.crypto?.randomUUID?.() || `${Date.timeStamp || Date.now()}_${Math.random().toString(16).slice(2)}`);
      localStorage.setItem('genesis.conversation.session', sessionId);
    } catch (_) {}
    history.querySelectorAll('.turn').forEach(n => n.remove());
    emptyState.hidden = false;
    notice('Thread cleared. Mind state kept.');
  });

  $('memoryButton').addEventListener('click', loadMemory);
  $('memorySearch').addEventListener('input', renderMemory);
  $('attachButton').addEventListener('click', chooseImage);
  $('emptyImageButton').addEventListener('click', chooseImage);
  $('imageInput').addEventListener('change', event => {prepareImage(event.target.files?.[0]); event.target.value = '';});
  $('cameraButton').addEventListener('click', startCamera);
  $('teachPhraseButton').addEventListener('click', openTeach);
  $('emptyTeachButton').addEventListener('click', openTeach);
  $('moreButton').addEventListener('click', () => {$('moreTools').hidden = !$('moreTools').hidden; $('moreButton').setAttribute('aria-expanded', String(!$('moreTools').hidden));});
  $('researchButton').addEventListener('click', () => {if (state.busy) return; formError('researchError', ''); showDialog('researchDialog'); $('sourceUrl').focus();});
  $('stopWaiting').addEventListener('click', () => state.controller?.abort('user'));
  window.addEventListener('pagehide', () => {stopCamera(); stopAudio(); if (state.recording) state.recognition?.abort(); for (const url of state.thumbnailUrls) URL.revokeObjectURL(url); if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);});
  document.addEventListener('visibilitychange', () => {if (document.hidden) {stopCamera(); if ($('cameraDialog').open) $('cameraDialog').close(); if (state.recording) state.recognition?.abort();}});
  globalThis.speechSynthesis?.addEventListener('voiceschanged', refreshVoices);
  refreshVoices(); setupDictation(); updateSend(); applyCapabilities(); refreshAll();
})();
