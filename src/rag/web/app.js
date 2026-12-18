/* Live client logic for Hybrid RAG Workbench */
(() => {
  const els = {
    headerSubtitle: document.getElementById("header-subtitle"),
    backendDot: document.getElementById("backend-dot"),
    backendText: document.getElementById("backend-text"),
    docsCount: document.getElementById("docs-count"),
    docsList: document.getElementById("docs-list"),
    reindexBtn: document.getElementById("reindex-btn"),
    reindexLabel: document.getElementById("reindex-label"),
    specList: document.getElementById("spec-list"),
    toolsCount: document.getElementById("tools-count"),
    toolsList: document.getElementById("tools-list"),
    notesCount: document.getElementById("notes-count"),
    notesList: document.getElementById("notes-list"),
    viewXray: document.getElementById("view-xray"),
    viewAgent: document.getElementById("view-agent"),
    viewDemo: document.getElementById("view-demo"),
    xrayInput: document.getElementById("xray-input"),
    xrayRunBtn: document.getElementById("xray-run-btn"),
    xrayAnswerCard: document.getElementById("xray-answer-card"),
    xrayMatrix: document.getElementById("xray-matrix"),
    feed: document.getElementById("conversation-feed"),
    panelTrace: document.getElementById("panel-trace"),
    panelMemory: document.getElementById("panel-memory"),
    promptInput: document.getElementById("prompt-input"),
    sendBtn: document.getElementById("send-agent-btn"),
    runDemoBtn: document.getElementById("run-demo-btn"),
    clearMemoryBtn: document.getElementById("clear-memory-btn"),
    newSessionBtn: document.getElementById("new-session-btn"),
    tabTrace: document.getElementById("tab-trace"),
    tabMemory: document.getElementById("tab-memory"),
    settingsModal: document.getElementById("settings-modal"),
    openSettingsBtn: document.getElementById("open-settings-btn"),
    closeSettingsBtn: document.getElementById("close-settings-btn"),
    cancelSettingsBtn: document.getElementById("cancel-settings-btn"),
    saveSettingsBtn: document.getElementById("save-settings-btn"),
    cfgOllamaUrl: document.getElementById("cfg-ollama-url"),
    cfgOllamaModel: document.getElementById("cfg-ollama-model"),
    cfgApiUrl: document.getElementById("cfg-api-url"),
    cfgApiModel: document.getElementById("cfg-api-model"),
    cfgApiKey: document.getElementById("cfg-api-key"),
  };

  let currentTurns = [];
  let isBusy = false;
  let lastHealth = null;

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function modeLabel(mode) {
    if (mode === "ollama") return "Ollama Local";
    if (mode === "api") return "API Backend";
    return "Extractive Fallback";
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function switchView(viewName) {
    const views = { xray: els.viewXray, agent: els.viewAgent, demo: els.viewDemo };
    Object.entries(views).forEach(([key, node]) => {
      node.classList.toggle("hidden", key !== viewName);
    });
    document.querySelectorAll(".view-tab").forEach((btn) => {
      const active = btn.getAttribute("data-view") === viewName;
      btn.classList.toggle("tab-active", active);
      btn.classList.toggle("tab-idle", !active);
    });
  }

  function setBusy(busy) {
    isBusy = busy;
    [els.xrayRunBtn, els.sendBtn, els.runDemoBtn, els.reindexBtn].forEach((btn) => {
      if (!btn) return;
      btn.disabled = busy;
      btn.classList.toggle("opacity-60", busy);
    });
    els.xrayRunBtn.textContent = busy ? "Running..." : "Run Pipeline Trace";
    els.sendBtn.textContent = busy ? "Running..." : "Execute";
  }

  async function refreshSidebar() {
    const [health, docs, tools, notes] = await Promise.all([
      apiJson("/api/health"),
      apiJson("/api/documents"),
      apiJson("/api/tools"),
      apiJson("/api/notes"),
    ]);
    lastHealth = health;

    els.headerSubtitle.textContent = `${health.indexed_chunks} indexed chunks · RRF k=${health.config?.rrf_k ?? 60}`;
    if (health.active_backend === "ollama") {
      els.backendDot.className = "w-2 h-2 rounded-full bg-emerald";
      els.backendText.textContent = `Ollama · ${health.ollama_model}`;
    } else if (health.active_backend === "api") {
      els.backendDot.className = "w-2 h-2 rounded-full bg-cobalt";
      els.backendText.textContent = `Gemini API · ${health.llm_api_model}`;
    } else {
      els.backendDot.className = "w-2 h-2 rounded-full bg-amber";
      els.backendText.textContent = `Offline Fallback (add GEMINI_API_KEY)`;
    }

    const cfg = health.config || {};
    els.specList.innerHTML = [
      ["Embedder", cfg.embedding_model || "all-MiniLM-L6-v2"],
      ["Reranker", (cfg.reranker_model || "ms-marco-MiniLM-L-6-v2").split("/").pop()],
      ["Fusion", `RRF (k=${cfg.rrf_k ?? 60}, top=${cfg.rrf_top_k ?? 12})`],
      ["Generator", health.active_backend === "ollama" ? health.ollama_model : (health.llm_api_model || "gemini-3.5-flash-lite")],
    ]
      .map(
        ([k, v]) => `
        <div class="flex items-center justify-between gap-2 py-0.5">
          <dt class="text-muted">${escapeHtml(k)}</dt>
          <dd class="text-ink truncate text-right" title="${escapeHtml(v)}">${escapeHtml(v)}</dd>
        </div>`
      )
      .join("");

    els.docsCount.textContent = String(docs.documents.length);
    els.docsList.innerHTML = docs.documents
      .map(
        (doc) => `
        <li>
          <button data-doc="${escapeHtml(doc.name)}" class="doc-item w-full text-left px-2.5 py-1.5 rounded-md bg-canvas border border-line hover:border-cobalt transition-colors flex items-center justify-between gap-2" type="button">
            <span class="font-mono text-[11px] text-ink truncate">${escapeHtml(doc.name)}</span>
            <span class="font-mono text-[10px] text-cobalt bg-cobalt-soft px-1.5 py-0.5 rounded shrink-0">${doc.chunks}c</span>
          </button>
        </li>`
      )
      .join("");

    els.docsList.querySelectorAll(".doc-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const name = btn.getAttribute("data-doc");
        els.xrayInput.value = `Summarize the key concepts in ${name}`;
        switchView("xray");
        els.xrayInput.focus();
      });
    });

    els.toolsCount.textContent = String(tools.tools.length);
    els.toolsList.innerHTML = tools.tools
      .map(
        (t) => `
        <li title="${escapeHtml(t.description)}" class="px-2 py-1 rounded hover:bg-canvas font-mono text-[11px] text-ink truncate">
          ${escapeHtml(t.name)}
        </li>`
      )
      .join("");

    els.notesCount.textContent = String(notes.notes.length);
    els.notesList.innerHTML = notes.notes.length
      ? notes.notes
          .map(
            (name) => `
          <li>
            <button data-note="${escapeHtml(name)}" class="note-item w-full text-left px-2 py-1 rounded hover:bg-canvas font-mono text-[11px] text-emerald truncate" type="button">
              ${escapeHtml(name)}
            </button>
          </li>`
          )
          .join("")
      : `<li class="px-2 py-1 text-[11px] text-muted">No saved notes</li>`;

    els.notesList.querySelectorAll(".note-item").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const name = btn.getAttribute("data-note");
        try {
          const note = await apiJson(`/api/notes?name=${encodeURIComponent(name)}`);
          switchView("agent");
          appendNotePreview(note.name, note.content);
        } catch (err) {
          appendErrorCard(err.message);
        }
      });
    });
  }

  function rankDeltaBadge(item) {
    if (item.previous_rank == null) return "";
    const diff = item.previous_rank - item.rank;
    if (diff > 0) {
      return `<span class="font-mono text-[10px] px-1.5 py-0.5 rounded bg-emerald-soft text-emerald">+${diff} ▲</span>`;
    }
    if (diff < 0) {
      return `<span class="font-mono text-[10px] px-1.5 py-0.5 rounded bg-crimson-soft text-crimson">${diff} ▼</span>`;
    }
    return `<span class="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slatex-soft text-muted">=</span>`;
  }

  function renderStageColumn(title, subtitle, accentClass, items, showDelta = false) {
    const cards = (items || [])
      .map(
        (item) => `
        <div class="bg-canvas border border-line rounded-md p-2.5 space-y-1.5">
          <div class="flex items-center justify-between gap-1.5">
            <div class="flex items-center gap-1.5 min-w-0">
              <span class="font-mono text-[11px] font-semibold text-ink">#${item.rank}</span>
              <span class="font-mono text-[11px] text-cobalt truncate" title="${escapeHtml(item.citation)}">[${escapeHtml(item.citation)}]</span>
            </div>
            <div class="flex items-center gap-1 shrink-0">
              ${showDelta ? rankDeltaBadge(item) : ""}
              <span class="font-mono text-[10px] text-muted">${Number(item.score).toFixed(3)}</span>
            </div>
          </div>
          <p class="text-[11px] leading-relaxed text-muted line-clamp-3">${escapeHtml(item.text)}</p>
        </div>`
      )
      .join("");

    return `
      <div class="bg-surface border border-line rounded-lg p-3.5 flex flex-col gap-2.5">
        <div class="border-b border-line pb-2">
          <div class="font-display font-bold text-[13px] ${accentClass}">${escapeHtml(title)}</div>
          <div class="font-mono text-[11px] text-muted">${escapeHtml(subtitle)}</div>
        </div>
        <div class="space-y-2 max-h-[420px] overflow-y-auto pr-0.5">
          ${cards || '<div class="text-[12px] text-muted">No candidates</div>'}
        </div>
      </div>`;
  }

  function renderXrayResult(res) {
    const modeTag = res.used_ollama
      ? '<span class="font-mono text-[11px] px-2 py-0.5 rounded-full bg-emerald-soft text-emerald">Live LLM Grounded</span>'
      : '<span class="font-mono text-[11px] px-2 py-0.5 rounded-full bg-amber-soft text-amber">Extractive Fallback</span>';

    const cites = (res.citations || [])
      .map((c) => `<span class="font-mono text-[11px] px-2 py-0.5 rounded bg-cobalt-soft text-cobalt">[${escapeHtml(c)}]</span>`)
      .join("");

    els.xrayAnswerCard.innerHTML = `
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
        <div>
          <div class="font-mono text-[11px] text-muted">Stage 5 · Grounded Answer</div>
          <h2 class="font-display font-bold text-[15px] text-ink">${escapeHtml(res.query)}</h2>
        </div>
        ${modeTag}
      </div>
      <div class="text-[14px] leading-relaxed text-ink whitespace-pre-wrap">${escapeHtml(res.answer)}</div>
      <div class="pt-3 border-t border-line flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="font-mono text-[11px] text-muted">Citations:</span>
          ${cites || '<span class="text-[12px] text-muted">None</span>'}
        </div>
        <details class="w-full mt-2">
          <summary class="cursor-pointer font-mono text-[11px] text-cobalt hover:underline">Inspect Exact Grounded Prompt</summary>
          <pre class="mt-2 p-3 rounded-md bg-canvas border border-line font-mono text-[11px] text-ink whitespace-pre-wrap overflow-x-auto max-h-64">${escapeHtml(res.prompt)}</pre>
        </details>
      </div>`;

    const tr = res.trace || {};
    els.xrayMatrix.innerHTML = [
      renderStageColumn("1. Dense Vector", "Cosine similarity (384-d)", "text-cobalt", tr.dense_results),
      renderStageColumn("2. Sparse BM25", "Lexical term frequency", "text-amber", tr.sparse_results),
      renderStageColumn("3. RRF Fusion", "1 / (k + rank) · k=60", "text-slatex", tr.rrf_results),
      renderStageColumn("4. Cross-Encoder", "Pairwise rerank · top 4", "text-emerald", tr.reranked_results, true),
    ].join("");
  }

  async function runXrayQuery(overrideText = null) {
    if (isBusy) return;
    const question = (overrideText !== null ? overrideText : els.xrayInput.value).trim();
    if (!question) return;
    if (overrideText !== null) els.xrayInput.value = question;

    setBusy(true);
    try {
      const res = await apiJson("/api/query", {
        method: "POST",
        body: JSON.stringify({ question }),
      });
      renderXrayResult(res);
    } catch (err) {
      els.xrayAnswerCard.innerHTML = `<div class="text-crimson font-mono text-[12px]">Error: ${escapeHtml(err.message)}</div>`;
    } finally {
      setBusy(false);
    }
  }

  function renderTrace(turn, turnIndex) {
    if (!turn || !turn.steps || turn.steps.length === 0) {
      els.panelTrace.innerHTML = `
        <div class="bg-canvas border border-line rounded-md p-3 text-[12px] text-muted">
          Execute a task or click <strong class="text-ink">Run 3-Step Demo</strong> to inspect each ReAct step and tool observation.
        </div>`;
      return;
    }

    els.panelTrace.innerHTML = turn.steps
      .map((step) => {
        const actionHtml = step.action
          ? `
          <div class="space-y-1.5">
            <div class="flex items-center gap-1.5">
              <span class="font-mono text-[11px] text-muted">Tool:</span>
              <span class="font-mono text-[11px] px-1.5 py-0.5 rounded bg-cobalt-soft text-cobalt">${escapeHtml(step.action.name)}</span>
            </div>
            <pre class="bg-surface border border-line rounded p-2 font-mono text-[11px] text-ink overflow-x-auto">${escapeHtml(JSON.stringify(step.action.arguments || {}, null, 2))}</pre>
            <div class="border-l-2 border-emerald bg-emerald-soft/60 rounded-r p-2">
              <div class="font-mono text-[10px] uppercase text-emerald mb-0.5">Observation</div>
              <p class="text-[12px] text-ink whitespace-pre-wrap">${escapeHtml(step.observation || "")}</p>
            </div>
          </div>`
          : `<div class="font-mono text-[11px] text-emerald bg-emerald-soft px-2.5 py-1 rounded">Final Answer Ready</div>`;

        return `
        <div class="bg-canvas border border-line rounded-md p-3 space-y-2">
          <div class="flex items-center justify-between">
            <span class="font-display font-semibold text-[12px] text-ink">Step ${step.step_number}</span>
            <span class="font-mono text-[10px] text-muted">Turn #${turnIndex + 1}</span>
          </div>
          <p class="text-[12px] text-muted">${escapeHtml(step.thought)}</p>
          ${actionHtml}
        </div>`;
      })
      .join("");
  }

  function renderMemory(turns) {
    if (!turns || turns.length === 0) {
      els.panelMemory.innerHTML = `<div class="bg-canvas border border-line rounded-md p-3 text-[12px] text-muted">Session memory is empty.</div>`;
      return;
    }

    els.panelMemory.innerHTML = turns
      .map((t, idx) => {
        const cites = (t.citations || [])
          .map((c) => `<span class="font-mono text-[10px] px-1.5 py-0.5 rounded bg-cobalt-soft text-cobalt">[${escapeHtml(c)}]</span>`)
          .join("");
        return `
        <button data-turn-idx="${idx}" class="memory-card w-full text-left bg-canvas border border-line hover:border-cobalt rounded-md p-3 space-y-1.5 transition-colors" type="button">
          <div class="flex items-center justify-between">
            <span class="font-mono text-[11px] font-semibold text-cobalt">Turn #${idx + 1}</span>
            <span class="font-mono text-[10px] text-muted">${escapeHtml(modeLabel(t.mode))}</span>
          </div>
          <p class="text-[12px] text-ink">${escapeHtml(t.user_input)}</p>
          <div class="flex flex-wrap gap-1 pt-1 border-t border-line">
            ${cites || '<span class="text-[11px] text-muted">No citations</span>'}
          </div>
        </button>`;
      })
      .join("");

    els.panelMemory.querySelectorAll(".memory-card").forEach((card) => {
      card.addEventListener("click", () => {
        const idx = Number(card.getAttribute("data-turn-idx"));
        if (!Number.isNaN(idx) && currentTurns[idx]) {
          renderTrace(currentTurns[idx], idx);
          els.tabTrace.click();
        }
      });
    });
  }

  function renderConversation(turns) {
    if (!turns || turns.length === 0) {
      els.feed.innerHTML = `
        <div class="max-w-xl mx-auto mt-10 bg-surface border border-line rounded-lg p-6 text-center space-y-2">
          <h3 class="font-display font-bold text-[16px] text-ink">Tool &amp; ReAct Workspace</h3>
          <p class="text-[13px] text-muted">
            Run a task below or click <strong class="text-ink">Run 3-Step Demo</strong> to watch hybrid search, safe AST math, and markdown note persistence execute step by step.
          </p>
        </div>`;
      renderTrace(null, 0);
      renderMemory([]);
      return;
    }

    els.feed.innerHTML = turns
      .map((turn, idx) => {
        const cites = (turn.citations || [])
          .map((c) => `<span class="font-mono text-[11px] px-2 py-0.5 rounded bg-cobalt-soft text-cobalt">[${escapeHtml(c)}]</span>`)
          .join("");
        return `
        <div class="space-y-2.5">
          <div class="flex justify-end">
            <div class="max-w-2xl bg-subtle border border-line rounded-lg px-4 py-2.5">
              <div class="font-mono text-[10px] text-muted mb-0.5">Request · Turn #${idx + 1}</div>
              <p class="text-[13px] text-ink">${escapeHtml(turn.user_input)}</p>
            </div>
          </div>
          <div class="max-w-3xl bg-surface border border-line rounded-lg p-4 space-y-2.5">
            <div class="flex items-center justify-between border-b border-line pb-2">
              <span class="font-display font-semibold text-[13px] text-ink">Result</span>
              <div class="flex items-center gap-2.5">
                <button data-inspect-turn="${idx}" class="inspect-turn-btn font-mono text-[11px] text-cobalt hover:underline" type="button">
                  Inspect ${turn.steps.length} steps
                </button>
                <span class="font-mono text-[10px] px-2 py-0.5 rounded bg-emerald-soft text-emerald">${escapeHtml(modeLabel(turn.mode))}</span>
              </div>
            </div>
            <div class="text-[13px] leading-relaxed text-ink whitespace-pre-wrap">${escapeHtml(turn.final_answer)}</div>
            <div class="pt-2 border-t border-line flex flex-wrap items-center gap-1.5">
              <span class="font-mono text-[11px] text-muted">Sources:</span>
              ${cites || '<span class="text-[11px] text-muted">None</span>'}
            </div>
          </div>
        </div>`;
      })
      .join("");

    els.feed.querySelectorAll(".inspect-turn-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-inspect-turn"));
        if (!Number.isNaN(idx) && currentTurns[idx]) {
          renderTrace(currentTurns[idx], idx);
          els.tabTrace.click();
        }
      });
    });

    const lastIdx = turns.length - 1;
    renderTrace(turns[lastIdx], lastIdx);
    renderMemory(turns);
    els.feed.scrollTop = els.feed.scrollHeight;
  }

  function appendNotePreview(name, content) {
    const card = document.createElement("div");
    card.className = "max-w-3xl bg-surface border border-emerald/40 rounded-lg p-4 space-y-2";
    card.innerHTML = `
      <div class="font-mono text-[12px] font-semibold text-emerald border-b border-line pb-1.5">Saved Note: ${escapeHtml(name)}</div>
      <pre class="font-mono text-[11px] text-ink whitespace-pre-wrap overflow-x-auto">${escapeHtml(content)}</pre>`;
    els.feed.appendChild(card);
    els.feed.scrollTop = els.feed.scrollHeight;
  }

  function appendErrorCard(message) {
    const card = document.createElement("div");
    card.className = "max-w-2xl bg-crimson-soft border border-crimson/30 text-crimson rounded-lg p-3 font-mono text-[12px]";
    card.textContent = `Error: ${message}`;
    els.feed.appendChild(card);
    els.feed.scrollTop = els.feed.scrollHeight;
  }

  async function sendPrompt() {
    if (isBusy) return;
    const message = els.promptInput.value.trim();
    if (!message) return;
    setBusy(true);
    els.promptInput.value = "";
    try {
      const turn = await apiJson("/api/agent", {
        method: "POST",
        body: JSON.stringify({ message }),
      });
      currentTurns.push(turn);
      renderConversation(currentTurns);
      await refreshSidebar();
    } catch (err) {
      appendErrorCard(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function runDemo() {
    if (isBusy) return;
    setBusy(true);
    try {
      const data = await apiJson("/api/demo", { method: "POST", body: "{}" });
      currentTurns = data.turns || [];
      renderConversation(currentTurns);
      await refreshSidebar();
    } catch (err) {
      appendErrorCard(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function clearMemory() {
    if (isBusy) return;
    await apiJson("/api/memory/clear", { method: "POST", body: "{}" });
    currentTurns = [];
    renderConversation([]);
  }

  async function reindexCorpus() {
    if (isBusy) return;
    setBusy(true);
    els.reindexLabel.textContent = "Indexing...";
    try {
      await apiJson("/api/ingest", { method: "POST", body: "{}" });
      await refreshSidebar();
    } catch (err) {
      appendErrorCard(err.message);
    } finally {
      els.reindexLabel.textContent = "Re-index Corpus";
      setBusy(false);
    }
  }

  // Event wiring
  document.querySelectorAll(".view-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });

  document.querySelectorAll(".xray-chip").forEach((chip) => {
    chip.addEventListener("click", () => runXrayQuery(chip.textContent.trim()));
  });

  document.querySelectorAll(".quick-prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      els.promptInput.value = chip.textContent.trim();
      els.promptInput.focus();
    });
  });

  document.querySelectorAll(".demo-trigger").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.getAttribute("data-demo-action");
      if (action === "ingest") {
        await reindexCorpus();
        switchView("xray");
      } else if (action === "xray-rrf") {
        switchView("xray");
        await runXrayQuery("Why use Reciprocal Rank Fusion instead of raw score addition?");
      } else if (action === "xray-rerank") {
        switchView("xray");
        await runXrayQuery("How does Cross-Encoder reranking improve precision?");
      } else if (action === "tools-demo") {
        switchView("agent");
        await runDemo();
      }
    });
  });

  els.tabTrace.addEventListener("click", () => {
    els.tabTrace.className = "py-2.5 px-2 mr-4 text-[13px] font-semibold text-cobalt border-b-2 border-cobalt";
    els.tabMemory.className = "py-2.5 px-2 text-[13px] font-medium text-muted border-b-2 border-transparent hover:text-ink";
    els.panelTrace.classList.remove("hidden");
    els.panelMemory.classList.add("hidden");
  });

  els.tabMemory.addEventListener("click", () => {
    els.tabMemory.className = "py-2.5 px-2 text-[13px] font-semibold text-cobalt border-b-2 border-cobalt";
    els.tabTrace.className = "py-2.5 px-2 mr-4 text-[13px] font-medium text-muted border-b-2 border-transparent hover:text-ink";
    els.panelMemory.classList.remove("hidden");
    els.panelTrace.classList.add("hidden");
  });

  els.xrayRunBtn.addEventListener("click", () => runXrayQuery());
  els.xrayInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runXrayQuery();
    }
  });

  els.sendBtn.addEventListener("click", sendPrompt);
  els.runDemoBtn.addEventListener("click", runDemo);
  els.clearMemoryBtn.addEventListener("click", clearMemory);
  els.newSessionBtn.addEventListener("click", clearMemory);
  els.reindexBtn.addEventListener("click", reindexCorpus);

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });

  // Settings Modal
  function closeSettings() {
    els.settingsModal.classList.add("hidden");
  }

  els.openSettingsBtn.addEventListener("click", () => {
    if (lastHealth) {
      els.cfgOllamaUrl.value = lastHealth.ollama_base_url || "http://localhost:11434";
      els.cfgOllamaModel.value = lastHealth.ollama_model || "qwen2.5:0.5b";
      els.cfgApiUrl.value = lastHealth.llm_api_base_url || "https://api.openai.com/v1";
      els.cfgApiModel.value = lastHealth.llm_api_model || "gpt-4o-mini";
      els.cfgApiKey.value = "";
    }
    els.settingsModal.classList.remove("hidden");
  });
  els.closeSettingsBtn.addEventListener("click", closeSettings);
  els.cancelSettingsBtn.addEventListener("click", closeSettings);
  els.saveSettingsBtn.addEventListener("click", async () => {
    await apiJson("/api/config", {
      method: "POST",
      body: JSON.stringify({
        ollama_base_url: els.cfgOllamaUrl.value.trim(),
        ollama_model: els.cfgOllamaModel.value.trim(),
        llm_api_base_url: els.cfgApiUrl.value.trim(),
        llm_api_model: els.cfgApiModel.value.trim(),
        api_key: els.cfgApiKey.value.trim(),
      }),
    });
    closeSettings();
    await refreshSidebar();
  });

  (async function init() {
    try {
      await refreshSidebar();
      const mem = await apiJson("/api/memory");
      currentTurns = mem.turns || [];
      renderConversation(currentTurns);
    } catch (err) {
      appendErrorCard(`Failed to initialize workbench: ${err.message}`);
    }
  })();
})();
