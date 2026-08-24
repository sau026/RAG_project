/**
 * RAG AI Frontend — Application Logic
 * Connects to FastAPI backend at localhost:8000
 */

const API_BASE = 'http://localhost:8000';

// ============================================================
// State
// ============================================================
function getOrCreateSessionId() {
  let sessionId = localStorage.getItem('rag_session_id');
  if (!sessionId) {
    sessionId = 'session_' + Math.random().toString(36).substring(2, 15) + '_' + Date.now();
    localStorage.setItem('rag_session_id', sessionId);
  }
  return sessionId;
}

const state = {
  messages: [],
  isLoading: false,
  selectedFile: null,
  collections: [],
  sessionId: getOrCreateSessionId(),
};

// ============================================================
// DOM References
// ============================================================
const dom = {
  chatArea:          document.getElementById('chatArea'),
  messages:          document.getElementById('messages'),
  welcomeState:      document.getElementById('welcomeState'),
  queryInput:        document.getElementById('queryInput'),
  sendBtn:           document.getElementById('sendBtn'),
  clearChat:         document.getElementById('clearChat'),
  collectionsList:   document.getElementById('collectionsList'),
  activeCollection:  document.getElementById('activeCollection'),
  refreshCollections:document.getElementById('refreshCollections'),
  fileInput:         document.getElementById('fileInput'),
  uploadZone:        document.getElementById('uploadZone'),
  uploadBtn:         document.getElementById('uploadBtn'),
  uploadStatus:      document.getElementById('uploadStatus'),
  uploadFileInfo:    document.getElementById('uploadFileInfo'),
  uploadFileName:    document.getElementById('uploadFileName'),
  removeFile:        document.getElementById('removeFile'),
  ingestCollection:  document.getElementById('ingestCollection'),
  nResults:          document.getElementById('nResults'),
  nResultsVal:       document.getElementById('nResultsVal'),
  minScore:          document.getElementById('minScore'),
  minScoreVal:       document.getElementById('minScoreVal'),
  statusDot:         document.getElementById('statusDot'),
  statusText:        document.getElementById('statusText'),
  collectionBadge:   document.getElementById('collectionBadge'),
  sidebar:           document.getElementById('sidebar'),
  sidebarToggle:     document.getElementById('sidebarToggle'),
  sidebarOpenBtn:    document.getElementById('sidebarOpenBtn'),
};

// ============================================================
// API Helpers
// ============================================================
async function apiGet(path) {
  const headers = {};
  if (state.sessionId) {
    headers['X-Session-ID'] = state.sessionId;
  }
  const res = await fetch(`${API_BASE}${path}`, { headers });
  if (!res.ok) throw new Error(`API ${res.status}: ${await res.text()}`);
  return res.json();
}

async function apiPost(path, body) {
  const headers = { 'Content-Type': 'application/json' };
  if (state.sessionId) {
    headers['X-Session-ID'] = state.sessionId;
  }
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: headers,
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `API error ${res.status}`);
  }
  return res.json();
}

async function apiPostForm(path, formData) {
  const headers = {};
  if (state.sessionId) {
    headers['X-Session-ID'] = state.sessionId;
  }
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: headers,
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
    throw new Error(err.detail || `API error ${res.status}`);
  }
  return res.json();
}

// ============================================================
// Health Check
// ============================================================
async function checkHealth() {
  try {
    const data = await apiGet('/health');
    if (data.status === 'ok') {
      dom.statusDot.className = 'status-dot online';
      dom.statusText.textContent = 'API Connected';
    }
  } catch {
    dom.statusDot.className = 'status-dot offline';
    dom.statusText.textContent = 'API Offline';
  }
}

// ============================================================
// Collections
// ============================================================
async function loadCollections() {
  dom.collectionsList.innerHTML = `
    <div class="loading-placeholder">
      <div class="skeleton"></div>
      <div class="skeleton" style="width:70%"></div>
    </div>`;
  try {
    const data = await apiGet('/collections');
    state.collections = data.collections || [];
    renderCollections();
    syncCollectionSelect();
  } catch (e) {
    dom.collectionsList.innerHTML = `<p style="font-size:0.75rem;color:var(--red)">Failed to load collections</p>`;
  }
}

function renderCollections() {
  if (!state.collections.length) {
    dom.collectionsList.innerHTML = `<p style="font-size:0.75rem;color:var(--text-muted)">No collections found. Ingest a document to create one.</p>`;
    return;
  }
  const activeCol = dom.activeCollection.value;
  dom.collectionsList.innerHTML = state.collections.map(col => `
    <div class="collection-item ${col.name === activeCol ? 'active' : ''}" data-col="${col.name}">
      <span class="col-name">${col.name}</span>
      <span class="col-badge">${col.total_chunks} chunks</span>
    </div>
  `).join('');

  dom.collectionsList.querySelectorAll('.collection-item').forEach(item => {
    item.addEventListener('click', () => {
      const colName = item.dataset.col;
      dom.activeCollection.value = colName;
      dom.collectionBadge.textContent = colName;
      renderCollections();
    });
  });
}

function syncCollectionSelect() {
  const existing = Array.from(dom.activeCollection.options).map(o => o.value);
  state.collections.forEach(col => {
    if (!existing.includes(col.name)) {
      const opt = document.createElement('option');
      opt.value = col.name;
      opt.textContent = col.name;
      dom.activeCollection.appendChild(opt);
    }
  });
}

// ============================================================
// Chat
// ============================================================
function showWelcome(show) {
  dom.welcomeState.style.display = show ? 'flex' : 'none';
}

function appendMessage(role, content, extra = {}) {
  showWelcome(false);

  const msgEl = document.createElement('div');
  msgEl.className = `message ${role}`;

  const avatarEmoji = role === 'user' ? '👤' : '🤖';
  const avatarSvg = role === 'assistant'
    ? `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
       </svg>`
    : '👤';

  let citationsHtml = '';
  if (extra.citations && extra.citations.length) {
    const cards = extra.citations.map(c => `
      <div class="citation-card">
        <span class="citation-label-tag">${escHtml(c.citation_label)}</span>
        <span class="citation-file" title="${escHtml(c.file_name)}">${escHtml(c.file_name)}</span>
        <span class="citation-score">${Math.round(c.similarity_score * 100)}%</span>
      </div>
    `).join('');
    citationsHtml = `<div class="citations-section">
      <span class="citations-label">Sources</span>${cards}
    </div>`;
  }

  let metaHtml = '';
  if (extra.model_used) {
    metaHtml = `<div class="message-meta">
      <span class="meta-badge">${escHtml(extra.model_used)}</span>
      ${extra.retrieved_count != null ? `Retrieved ${extra.retrieved_count} chunks` : ''}
    </div>`;
  }

  msgEl.innerHTML = `
    <div class="message-avatar">${role === 'assistant' ? avatarSvg : '👤'}</div>
    <div class="message-content">
      <div class="message-bubble">${formatText(content)}</div>
      ${citationsHtml}
      ${metaHtml}
    </div>
  `;

  dom.messages.appendChild(msgEl);
  scrollToBottom();
  return msgEl;
}

function appendTypingIndicator() {
  const el = document.createElement('div');
  el.className = 'message assistant';
  el.id = 'typingIndicator';
  el.innerHTML = `
    <div class="message-avatar">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
      </svg>
    </div>
    <div class="message-content">
      <div class="message-bubble">
        <div class="typing-indicator"><span></span><span></span><span></span></div>
      </div>
    </div>`;
  showWelcome(false);
  dom.messages.appendChild(el);
  scrollToBottom();
  return el;
}

function removeTypingIndicator() {
  const el = document.getElementById('typingIndicator');
  if (el) el.remove();
}

function appendError(text) {
  const el = document.createElement('div');
  el.className = 'error-message';
  el.innerHTML = `<span>⚠️</span> ${escHtml(text)}`;
  dom.messages.appendChild(el);
  scrollToBottom();
}

function scrollToBottom() {
  dom.chatArea.scrollTop = dom.chatArea.scrollHeight;
}

async function sendQuery() {
  const query = dom.queryInput.value.trim();
  if (!query || state.isLoading) return;

  const collection = dom.activeCollection.value;
  const nResults = parseInt(dom.nResults.value, 10);
  const minScore = parseInt(dom.minScore.value, 10) / 100;

  // Show user message
  appendMessage('user', query);
  dom.queryInput.value = '';
  autoResizeTextarea();

  // Show typing
  const typing = appendTypingIndicator();
  setLoading(true);
  let hasRemovedTyping = false;

  try {
    const headers = { 'Content-Type': 'application/json' };
    if (state.sessionId) {
      headers['X-Session-ID'] = state.sessionId;
    }
    const response = await fetch(`${API_BASE}/query`, {
      method: 'POST',
      headers: headers,
      body: JSON.stringify({
        query,
        collection_name: collection,
        n_results: nResults,
        min_similarity_score: minScore,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Unknown error' }));
      throw new Error(err.detail || `API error ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let assistantMessageEl = null;
    let bubbleEl = null;
    let accumulatedAnswer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // Keep partial line in buffer

      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const chunk = JSON.parse(line);
          if (chunk.event === 'info') {
            removeTypingIndicator();
            hasRemovedTyping = true;
            assistantMessageEl = appendMessage('assistant', '', {
              citations: chunk.citations,
              model_used: chunk.model_used,
              retrieved_count: chunk.retrieved_count,
            });
            bubbleEl = assistantMessageEl.querySelector('.message-bubble');
          } else if (chunk.event === 'token') {
            if (!hasRemovedTyping) {
              removeTypingIndicator();
              hasRemovedTyping = true;
              assistantMessageEl = appendMessage('assistant', '', {});
              bubbleEl = assistantMessageEl.querySelector('.message-bubble');
            }
            accumulatedAnswer += chunk.text;
            if (bubbleEl) {
              bubbleEl.innerHTML = formatText(accumulatedAnswer);
            }
            scrollToBottom();
          } else if (chunk.event === 'done') {
            // Stream complete
          }
        } catch (errJson) {
          console.error('Error parsing streaming JSON line:', errJson, line);
        }
      }
    }

    // Flush remaining buffer if any
    if (buffer.trim()) {
      try {
        const chunk = JSON.parse(buffer);
        if (chunk.event === 'token') {
          accumulatedAnswer += chunk.text;
          if (bubbleEl) bubbleEl.innerHTML = formatText(accumulatedAnswer);
        }
      } catch (errJson) {
        console.error('Error parsing trailing buffer:', errJson, buffer);
      }
    }

  } catch (e) {
    if (!hasRemovedTyping) {
      removeTypingIndicator();
    }
    appendError(`Query failed: ${e.message}`);
  } finally {
    setLoading(false);
  }
}

function setLoading(loading) {
  state.isLoading = loading;
  dom.sendBtn.disabled = loading || !dom.queryInput.value.trim();
  dom.sendBtn.classList.toggle('loading', loading);
}

// ============================================================
// Upload / Ingest
// ============================================================
function setFile(file) {
  if (!file) {
    state.selectedFile = null;
    dom.uploadFileInfo.style.display = 'none';
    dom.uploadBtn.disabled = true;
    return;
  }
  state.selectedFile = file;
  dom.uploadFileName.textContent = file.name;
  dom.uploadFileInfo.style.display = 'flex';
  dom.uploadBtn.disabled = false;
}

async function ingestDocument() {
  if (!state.selectedFile) return;
  const collection = dom.ingestCollection.value.trim() || 'policy_documents';

  dom.uploadBtn.disabled = true;
  dom.uploadBtn.classList.add('loading');
  dom.uploadBtn.textContent = 'Ingesting...';
  dom.uploadStatus.style.display = 'none';

  const formData = new FormData();
  formData.append('file', state.selectedFile);
  formData.append('collection_name', collection);

  try {
    const data = await apiPostForm('/ingest', formData);
    showUploadStatus('success',
      `✅ Indexed <strong>${data.chunks_indexed}</strong> chunks from <strong>${data.file_name}</strong> into <em>${data.collection_name}</em> (${data.total_collection_count} total vectors)`
    );
    setFile(null);
    await loadCollections();
  } catch (e) {
    showUploadStatus('error', `❌ ${e.message}`);
  } finally {
    dom.uploadBtn.disabled = false;
    dom.uploadBtn.classList.remove('loading');
    dom.uploadBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg> Ingest Document`;
  }
}

function showUploadStatus(type, html) {
  dom.uploadStatus.className = `upload-status ${type}`;
  dom.uploadStatus.innerHTML = html;
  dom.uploadStatus.style.display = 'block';
}

// ============================================================
// Helpers
// ============================================================
function escHtml(str) {
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function formatText(text) {
  // Minimal markdown-like formatting: bullet lists and bold
  return escHtml(text)
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n- /g, '<br>• ')
    .replace(/\n/g, '<br>');
}

function autoResizeTextarea() {
  const el = dom.queryInput;
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

// ============================================================
// Sidebar Mobile Toggle
// ============================================================
function openSidebar() {
  dom.sidebar.classList.add('open');
  overlay.classList.add('show');
}
function closeSidebar() {
  dom.sidebar.classList.remove('open');
  overlay.classList.remove('show');
}

const overlay = document.createElement('div');
overlay.className = 'sidebar-overlay';
document.body.appendChild(overlay);

// ============================================================
// Event Listeners
// ============================================================
// Send on button click or Enter key
dom.sendBtn.addEventListener('click', sendQuery);
dom.queryInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuery(); }
});
dom.queryInput.addEventListener('input', () => {
  autoResizeTextarea();
  dom.sendBtn.disabled = !dom.queryInput.value.trim() || state.isLoading;
});

// Clear chat
dom.clearChat.addEventListener('click', async () => {
  try {
    // Clear chat in backend database
    await apiPost('/session/clear', {});
  } catch (e) {
    console.error('Failed to clear backend session:', e);
  }
  // Generate a new session ID for a fresh conversation
  localStorage.removeItem('rag_session_id');
  state.sessionId = getOrCreateSessionId();

  dom.messages.innerHTML = '';
  showWelcome(true);
});

// Example chips
document.querySelectorAll('.example-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    dom.queryInput.value = chip.dataset.query;
    autoResizeTextarea();
    dom.sendBtn.disabled = false;
    sendQuery();
  });
});

// Refresh collections
dom.refreshCollections.addEventListener('click', loadCollections);

// Active collection change
dom.activeCollection.addEventListener('change', () => {
  dom.collectionBadge.textContent = dom.activeCollection.value;
  renderCollections();
});

// File upload
dom.uploadZone.addEventListener('click', () => dom.fileInput.click());
dom.fileInput.addEventListener('change', () => {
  if (dom.fileInput.files[0]) setFile(dom.fileInput.files[0]);
});
dom.uploadZone.addEventListener('dragover', e => { e.preventDefault(); dom.uploadZone.classList.add('drag-over'); });
dom.uploadZone.addEventListener('dragleave', () => dom.uploadZone.classList.remove('drag-over'));
dom.uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  dom.uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && (file.name.endsWith('.pdf') || file.name.endsWith('.txt'))) setFile(file);
});
dom.removeFile.addEventListener('click', () => setFile(null));
dom.uploadBtn.addEventListener('click', ingestDocument);

// Range sliders
dom.nResults.addEventListener('input', () => { dom.nResultsVal.textContent = dom.nResults.value; });
dom.minScore.addEventListener('input', () => { dom.minScoreVal.textContent = (parseInt(dom.minScore.value)/100).toFixed(2); });

// Sidebar mobile
dom.sidebarToggle.addEventListener('click', closeSidebar);
dom.sidebarOpenBtn.addEventListener('click', openSidebar);
overlay.addEventListener('click', closeSidebar);

async function loadChatHistory() {
  if (!state.sessionId) return;
  try {
    const history = await apiGet('/session/history');
    if (history && history.length) {
      dom.messages.innerHTML = '';
      showWelcome(false);
      history.forEach(turn => {
        appendMessage('user', turn.question);
        
        // Build citations in the same format if chunk_ids is present
        const extra = {};
        if (turn.chunk_ids) {
          extra.citations = turn.chunk_ids.split(',').filter(Boolean).map(cid => ({
            citation_label: '[Source]',
            file_name: 'Document excerpt',
            chunk_id: cid,
            similarity_score: 1.0,
          }));
        }
        
        appendMessage('assistant', turn.answer, extra);
      });
    }
  } catch (e) {
    console.error('Failed to load chat history:', e);
  }
}

// ============================================================
// Init
// ============================================================
(async () => {
  await checkHealth();
  await loadCollections();
  await loadChatHistory();
  setInterval(checkHealth, 30_000);
})();
