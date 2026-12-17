const $ = (id) => document.getElementById(id);

const state = {
  docs: [],
  history: [],
  selectedFiles: [],
};

// ---------------- Tabs ----------------
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $('tab-' + btn.dataset.tab).classList.add('active');
  });
});

// ---------------- Health & Settings ----------------
async function loadSettingsAndHealth() {
  const [settingsRes, healthRes] = await Promise.all([
    fetch('/api/settings'),
    fetch('/health'),
  ]);
  const s = await settingsRes.json();
  const h = await healthRes.json();

  const pPill = $('provider-pill');
  pPill.textContent = `AI: ${s.llm_provider.toUpperCase()} (${h.model})`;

  const oPill = $('ollama-pill');
  if (s.ollama && s.ollama.reachable) {
    oPill.className = 'pill ok';
    oPill.textContent = `Ollama: online (${s.ollama.models.length} models)`;
  } else {
    oPill.className = 'pill warn';
    oPill.textContent = 'Ollama: offline';
  }

  const cePill = $('ce-pill');
  cePill.textContent = s.cross_encoder_available
    ? `Reranker: ${s.reranker_mode} (CE ready)`
    : `Reranker: ${s.reranker_mode}`;

  $('set-provider').value = s.llm_provider;
  $('set-reranker').value = s.reranker_mode;
  $('set-ollama-url').value = s.ollama_base_url;
  $('set-ollama-model').value = s.ollama_model;
  $('set-ollama-embed').value = s.ollama_embedding_model;
  $('set-gemini-model').value = s.gemini_model;
  $('key-status').textContent = s.has_gemini_api_key ? '(key saved)' : '(not set)';
  $('set-topk').value = s.top_k;
  $('set-candk').value = s.candidate_k;
  $('set-dense-w').value = s.dense_weight;
  $('set-bm25-w').value = s.bm25_weight;
  $('set-rrf-k').value = s.rrf_k;
  $('set-min-rerank').value = s.min_rerank_score;

  const det = $('set-ollama-detected');
  det.innerHTML = '<option value="">-- pick detected model --</option>';
  if (s.ollama && s.ollama.models) {
    s.ollama.models.forEach((m) => {
      const opt = document.createElement('option');
      opt.value = m;
      opt.textContent = m;
      det.appendChild(opt);
    });
  }
}

$('set-ollama-detected').addEventListener('change', (e) => {
  if (e.target.value) $('set-ollama-model').value = e.target.value;
});

$('open-settings').onclick = async () => {
  await loadSettingsAndHealth();
  $('settings-msg').textContent = '';
  $('settings-modal').classList.add('open');
};
$('close-settings').onclick = () => $('settings-modal').classList.remove('open');

$('save-settings').onclick = async () => {
  $('settings-msg').textContent = 'Saving...';
  const payload = {
    llm_provider: $('set-provider').value,
    reranker_mode: $('set-reranker').value,
    ollama_base_url: $('set-ollama-url').value.trim(),
    ollama_model: $('set-ollama-model').value.trim(),
    ollama_embedding_model: $('set-ollama-embed').value.trim(),
    gemini_model: $('set-gemini-model').value.trim(),
    top_k: Number($('set-topk').value),
    candidate_k: Number($('set-candk').value),
    dense_weight: Number($('set-dense-w').value),
    bm25_weight: Number($('set-bm25-w').value),
    rrf_k: Number($('set-rrf-k').value),
    min_rerank_score: Number($('set-min-rerank').value),
  };
  const key = $('set-gemini-key').value.trim();
  if (key) payload.gemini_api_key = key;

  const res = await fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    $('set-gemini-key').value = '';
    $('settings-msg').textContent = 'Saved!';
    await loadSettingsAndHealth();
  } else {
    $('settings-msg').textContent = 'Failed to save settings.';
  }
};

$('reindex-btn').onclick = async () => {
  $('settings-msg').textContent = 'Re-indexing all documents...';
  const res = await fetch('/api/reindex', { method: 'POST' });
  const data = await res.json();
  $('settings-msg').textContent = res.ok
    ? `Re-indexed ${data.reindexed_documents} docs (${data.reindexed_chunks} chunks).`
    : (data.detail || 'Re-index failed.');
  await refreshDocuments();
};

// ---------------- Document Upload & Management ----------------
function renderSelectedFiles() {
  if (!state.selectedFiles.length) {
    $('selected-files').textContent = 'No files selected';
    return;
  }
  $('selected-files').textContent = state.selectedFiles.map((f) => f.name).join(', ');
}

$('dropzone').onclick = () => $('file-input').click();
$('file-input').onchange = (e) => {
  state.selectedFiles = Array.from(e.target.files || []);
  renderSelectedFiles();
};
$('dropzone').addEventListener('dragover', (e) => {
  e.preventDefault();
  $('dropzone').classList.add('drag');
});
$('dropzone').addEventListener('dragleave', () => $('dropzone').classList.remove('drag'));
$('dropzone').addEventListener('drop', (e) => {
  e.preventDefault();
  $('dropzone').classList.remove('drag');
  state.selectedFiles = Array.from(e.dataTransfer.files || []);
  renderSelectedFiles();
});

async function refreshDocuments() {
  const docs = await (await fetch('/api/documents')).json();
  state.docs = docs;
  $('doc-count').textContent = String(docs.length);

  const list = $('docs-list');
  list.innerHTML = '';
  if (!docs.length) {
    list.textContent = 'No documents uploaded yet.';
  } else {
    docs.forEach((d) => {
      const row = document.createElement('div');
      row.className = 'doc-item';
      const info = document.createElement('div');
      const title = document.createElement('div');
      title.innerHTML = `<strong>${escapeHtml(d.filename)}</strong>`;
      const meta = document.createElement('div');
      meta.className = 'doc-meta';
      meta.textContent = `${d.subject} • ${d.pages} pp • ${d.chunks} chunks • ${d.embedding_backend || 'vector'}`;
      info.append(title, meta);

      const del = document.createElement('button');
      del.className = 'ghost';
      del.textContent = 'Delete';
      del.onclick = async () => {
        await fetch(`/api/documents/${d.id}`, { method: 'DELETE' });
        refreshDocuments();
      };
      row.append(info, del);
      list.appendChild(row);
    });
  }

  const subjects = [...new Set(docs.map((d) => d.subject))].sort();
  const chips = $('subject-chips');
  chips.innerHTML = '';
  subjects.forEach((s) => {
    const c = document.createElement('span');
    c.className = 'chip';
    c.textContent = s;
    c.onclick = () => ($('subject').value = s);
    chips.appendChild(c);
  });

  const filter = $('subject-filter');
  const cur = filter.value;
  filter.innerHTML = '<option value="">All subjects</option>';
  subjects.forEach((s) => {
    const opt = document.createElement('option');
    opt.value = s;
    opt.textContent = s;
    filter.appendChild(opt);
  });
  filter.value = subjects.includes(cur) ? cur : '';
}

$('upload-btn').onclick = async () => {
  const subject = $('subject').value.trim();
  if (!subject) {
    $('upload-status').textContent = 'Please enter a subject name.';
    return;
  }
  if (!state.selectedFiles.length) {
    $('upload-status').textContent = 'Please select one or more files.';
    return;
  }

  $('upload-btn').disabled = true;
  $('upload-status').textContent = `Indexing ${state.selectedFiles.length} file(s)...`;
  const fd = new FormData();
  fd.append('subject', subject);
  state.selectedFiles.forEach((f) => fd.append('files', f));

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) {
      $('upload-status').textContent = data.detail || 'Upload failed.';
    } else {
      const items = data.uploaded || [data];
      const totalChunks = items.reduce((acc, x) => acc + x.chunks, 0);
      $('upload-status').textContent = `Indexed ${items.length} file(s), ${totalChunks} chunks (${items[0].embedding_backend}).`;
      state.selectedFiles = [];
      $('file-input').value = '';
      renderSelectedFiles();
      await refreshDocuments();
    }
  } finally {
    $('upload-btn').disabled = false;
  }
};

// ---------------- Multi-Question Composer ----------------
function detectQuestionCount(text) {
  const lines = (text || '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  let count = 0;
  lines.forEach((line) => {
    const qMarks = (line.match(/\?/g) || []).length;
    count += qMarks >= 2 ? qMarks : 1;
  });
  return count;
}

function updateDetectedBadge() {
  if ($('builder-toggle').checked) {
    const rows = Array.from(document.querySelectorAll('.builder-q-input'))
      .map((el) => el.value.trim())
      .filter(Boolean);
    $('detected-count').textContent = `${rows.length} question(s) in builder`;
  } else {
    const n = detectQuestionCount($('question-input').value);
    $('detected-count').textContent = `${n} question(s) detected`;
  }
}

function addBuilderRow(value = '') {
  const row = document.createElement('div');
  row.className = 'multi-q-row';
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'builder-q-input';
  input.placeholder = 'Enter a study question...';
  input.value = value;
  input.addEventListener('input', updateDetectedBadge);

  const remove = document.createElement('button');
  remove.className = 'secondary';
  remove.textContent = 'Remove';
  remove.onclick = () => {
    if (document.querySelectorAll('.multi-q-row').length > 1) {
      row.remove();
      updateDetectedBadge();
    }
  };
  row.append(input, remove);
  $('multi-q-list').appendChild(row);
  updateDetectedBadge();
}

$('builder-toggle').addEventListener('change', (e) => {
  const on = e.target.checked;
  $('single-composer').style.display = on ? 'none' : 'flex';
  $('builder-composer').style.display = on ? 'block' : 'none';
  if (on && !$('multi-q-list').children.length) {
    addBuilderRow();
    addBuilderRow();
  }
  updateDetectedBadge();
});
$('add-q-row').onclick = () => addBuilderRow();
$('question-input').addEventListener('input', updateDetectedBadge);

// ---------------- Ranking Card Renderer ----------------
function renderRankCards(sources) {
  if (!sources || !sources.length) {
    return '<div class="muted small">No chunks passed the ranking threshold.</div>';
  }
  return sources
    .map((s, idx) => {
      const rank = s.final_rank || idx + 1;
      const dense = s.dense_rank ? `${s.dense_score} (#${s.dense_rank})` : '—';
      const bm25 = s.bm25_rank ? `${s.bm25_score} (#${s.bm25_rank})` : '—';
      const rrf = s.rrf_rank ? `${s.rrf_norm} (#${s.rrf_rank})` : '—';
      const terms = (s.matched_terms || []).slice(0, 6).join(', ');
      const via = (s.retrieval_sources || []).join(' + ') || 'hybrid';

      return `
        <div class="rank-card">
          <div class="rank-head">
            <strong>#${rank} [${escapeHtml(s.filename)}, p. ${s.page}]</strong>
            <span class="pill accent">Rerank: ${s.rerank_score} (${escapeHtml(via)})</span>
          </div>
          <div class="score-grid">
            <span class="metric">RRF Fusion: ${rrf}</span>
            <span class="metric">Dense Vector: ${dense}</span>
            <span class="metric">BM25 Sparse: ${bm25}</span>
            ${terms ? `<span class="metric">Matched terms: ${escapeHtml(terms)}</span>` : ''}
          </div>
          <div class="excerpt">${escapeHtml(s.excerpt || '')}</div>
        </div>
      `;
    })
    .join('');
}

// ---------------- Chat Execution ----------------
function appendUserMessage(text) {
  const box = $('chat-box');
  const div = document.createElement('div');
  div.className = 'msg user';
  div.innerHTML = `<div class="msg-header"><strong>You</strong><span>Question</span></div><div class="answer-text">${escapeHtml(text)}</div>`;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function appendBotPlaceholder() {
  const box = $('chat-box');
  const div = document.createElement('div');
  div.className = 'msg';
  div.innerHTML = `<div class="msg-header"><strong>StudyBuddy</strong><span>Searching Hybrid Index &amp; Reranking...</span></div><div class="answer-text muted">Retrieving BM25 + Vector candidates, fusing with RRF, and reranking...</div>`;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

function renderBotResult(container, data) {
  const results = data.results || [];
  const meta = `${data.sub_questions.length} question(s) • ${data.model_used} • ${data.reranker}`;

  let bodyHtml = '';
  if (results.length <= 1) {
    const r = results[0] || { answer: data.answer, sources: data.sources || [], stats: {} };
    bodyHtml = `
      <div class="answer-text">${escapeHtml(r.answer)}</div>
      <details class="inspector">
        <summary>How sources were retrieved &amp; ranked (${r.sources.length} final chunks • Dense: ${r.stats.dense_count || 0}, BM25: ${r.stats.bm25_count || 0})</summary>
        <div class="rank-list">${renderRankCards(r.sources)}</div>
      </details>
    `;
  } else {
    bodyHtml = results
      .map(
        (r, i) => `
      <div class="subq-card">
        <div class="subq-title">Q${i + 1}. ${escapeHtml(r.question)}</div>
        <div class="answer-text">${escapeHtml(r.answer)}</div>
        <details class="inspector">
          <summary>Ranking Inspector for Q${i + 1} (${r.sources.length} ranked chunks • Dense: ${r.stats.dense_count || 0}, BM25: ${r.stats.bm25_count || 0})</summary>
          <div class="rank-list">${renderRankCards(r.sources)}</div>
        </details>
      </div>
    `
      )
      .join('');
  }

  container.innerHTML = `
    <div class="msg-header"><strong>StudyBuddy</strong><span>${escapeHtml(meta)}</span></div>
    ${bodyHtml}
  `;
  $('chat-box').scrollTop = $('chat-box').scrollHeight;
}

async function submitQuestions(payload, displayPrompt) {
  appendUserMessage(displayPrompt);
  const botEl = appendBotPlaceholder();
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...payload,
        subject: $('subject-filter').value || null,
        history: state.history,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      botEl.innerHTML = `<div class="msg-header"><strong>StudyBuddy</strong><span>Error</span></div><div class="answer-text">${escapeHtml(data.detail || 'Request failed.')}</div>`;
      return;
    }
    renderBotResult(botEl, data);
    state.history.push({ role: 'user', content: displayPrompt });
    state.history.push({ role: 'assistant', content: data.answer });
  } catch (err) {
    botEl.innerHTML = `<div class="msg-header"><strong>StudyBuddy</strong><span>Error</span></div><div class="answer-text">${escapeHtml(err.message)}</div>`;
  }
}

$('send-btn').onclick = () => {
  const text = $('question-input').value.trim();
  if (!text) return;
  $('question-input').value = '';
  updateDetectedBadge();
  submitQuestions({ question: text, smart_split: $('smart-split').checked }, text);
};

$('question-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('send-btn').click();
  }
});

$('send-builder-btn').onclick = () => {
  const qs = Array.from(document.querySelectorAll('.builder-q-input'))
    .map((el) => el.value.trim())
    .filter(Boolean);
  if (!qs.length) return;
  const display = qs.map((q, i) => `${i + 1}. ${q}`).join('\n');
  submitQuestions({ questions: qs }, display);
};

$('clear-chat').onclick = () => {
  state.history = [];
  $('chat-box').innerHTML = '';
};

// ---------------- Hybrid Search Lab ----------------
$('lab-search-btn').onclick = async () => {
  const query = $('lab-query').value.trim();
  if (!query) return;
  $('lab-results').innerHTML = 'Running Dense + BM25 + RRF + Reranker...';

  const res = await fetch('/api/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, subject: $('subject-filter').value || null }),
  });
  const data = await res.json();
  if (!res.ok) {
    $('lab-results').textContent = data.detail || 'Search failed.';
    return;
  }

  $('lab-stats').innerHTML = `
    <span class="pill accent">Reranker: ${escapeHtml(data.reranker)}</span>
    <span class="pill">Dense hits: ${data.stats.dense_count}</span>
    <span class="pill">BM25 hits: ${data.stats.bm25_count}</span>
    <span class="pill">Fused candidates: ${data.stats.fused_count}</span>
    <span class="pill ok">Final Top-K: ${data.hits.length}</span>
  `;
  $('lab-results').innerHTML = renderRankCards(data.hits);
};

// ---------------- Quiz & Flashcards ----------------
$('gen-quiz-btn').onclick = async () => {
  $('study-status').textContent = 'Generating grounded quiz from your notes...';
  $('study-output').innerHTML = '';
  const res = await fetch('/api/study/quiz', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      subject: $('subject-filter').value || null,
      topic: $('study-topic').value.trim() || null,
      count: Number($('study-count').value),
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    $('study-status').textContent = data.detail || 'Failed to generate quiz.';
    return;
  }
  $('study-status').textContent = `Generated ${data.questions.length} questions (${data.model_used} • ${data.selection_mode}).`;

  const out = $('study-output');
  data.questions.forEach((q, qi) => {
    const card = document.createElement('div');
    card.className = 'quiz-card';
    card.innerHTML = `<strong>Q${qi + 1}. ${escapeHtml(q.question)}</strong>`;
    const exp = document.createElement('div');
    exp.className = 'muted small';
    exp.style.marginTop = '8px';
    exp.style.display = 'none';
    exp.textContent = `${q.explanation} ${q.source || ''}`;

    q.options.forEach((opt, oi) => {
      const btn = document.createElement('button');
      btn.className = 'quiz-opt';
      btn.textContent = `${String.fromCharCode(65 + oi)}. ${opt}`;
      btn.onclick = () => {
        card.querySelectorAll('.quiz-opt').forEach((b, idx) => {
          b.disabled = true;
          if (idx === q.answer_index) b.classList.add('correct');
          else if (idx === oi) b.classList.add('wrong');
        });
        exp.style.display = 'block';
      };
      card.appendChild(btn);
    });
    card.appendChild(exp);
    out.appendChild(card);
  });
};

$('gen-cards-btn').onclick = async () => {
  $('study-status').textContent = 'Generating flashcards from your notes...';
  $('study-output').innerHTML = '';
  const res = await fetch('/api/study/flashcards', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      subject: $('subject-filter').value || null,
      topic: $('study-topic').value.trim() || null,
      count: Number($('study-count').value),
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    $('study-status').textContent = data.detail || 'Failed to generate flashcards.';
    return;
  }
  $('study-status').textContent = `Generated ${data.cards.length} flashcards — click any card to flip.`;

  const grid = document.createElement('div');
  grid.className = 'flashcard-grid';
  data.cards.forEach((c) => {
    const card = document.createElement('div');
    card.className = 'flashcard';
    let flipped = false;
    const render = () => {
      card.classList.toggle('flipped', flipped);
      card.innerHTML = flipped
        ? `<div><div class="small muted">ANSWER</div><div style="margin-top:6px">${escapeHtml(c.back)}</div></div><div class="small muted">${escapeHtml(c.source || '')}</div>`
        : `<div><div class="small muted">CONCEPT (click to flip)</div><strong style="display:block;margin-top:6px">${escapeHtml(c.front)}</strong></div><div class="small muted">${escapeHtml(c.source || '')}</div>`;
    };
    card.onclick = () => {
      flipped = !flipped;
      render();
    };
    render();
    grid.appendChild(card);
  });
  $('study-output').appendChild(grid);
};

// ---------------- Summary ----------------
$('gen-summary-btn').onclick = async () => {
  $('summary-output').textContent = 'Generating grounded study summary...';
  const res = await fetch('/api/study/summary', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      subject: $('subject-filter').value || null,
      topic: $('summary-topic').value.trim() || null,
    }),
  });
  const data = await res.json();
  $('summary-output').textContent = res.ok ? data.summary : (data.detail || 'Summary failed.');
};

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// Init
loadSettingsAndHealth();
refreshDocuments();
updateDetectedBadge();
