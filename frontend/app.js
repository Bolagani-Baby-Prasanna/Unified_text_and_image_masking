/* LayoutLMv3 Studio — Fully Offline Frontend Controller */

const state = {
  docs: [],
  activeDoc: null,
  currentPage: 1,
  selectedBlockId: null,
  pulseBlockId: null,
  queuedFiles: [],
  settings: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function toast(message, kind = "info") {
  const box = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = message;
  box.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

/* -------------------------------------------------------------------------
 * Navigation
 * ------------------------------------------------------------------------- */
function switchTab(tabName) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "layout" && state.activeDoc) {
    renderLayoutViewer();
  } else if (tabName === "settings") {
    loadSettings();
  } else if (tabName === "qa") {
    loadQaHistory();
  }
}

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.querySelectorAll(".subtab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`subtab-${btn.dataset.subtab}`).classList.add("active");
  });
});

/* -------------------------------------------------------------------------
 * Document List & Selection
 * ------------------------------------------------------------------------- */
async function loadDocumentList(query = "") {
  try {
    const data = await apiFetch(`/api/documents${query ? `?q=${encodeURIComponent(query)}` : ""}`);
    state.docs = data.documents || [];
    renderSidebarDocs();
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderSidebarDocs() {
  const list = $("sidebarDocList");
  if (!state.docs.length) {
    list.innerHTML = `<div class="empty-hint">No stored documents yet.</div>`;
    return;
  }
  list.innerHTML = state.docs
    .map((d) => {
      const active = state.activeDoc && state.activeDoc.doc_id === d.doc_id ? "active" : "";
      return `
        <div class="doc-item ${active}" data-id="${escapeHtml(d.doc_id)}">
          <div class="doc-item-title" title="${escapeHtml(d.title)}">${escapeHtml(d.title)}</div>
          <div class="doc-item-meta">${d.page_count} pg &bull; ${d.total_words} words</div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".doc-item").forEach((el) => {
    el.addEventListener("click", () => selectDocument(el.dataset.id));
  });
}

async function selectDocument(docId, switchToTab = null) {
  try {
    const doc = await apiFetch(`/api/documents/${encodeURIComponent(docId)}`);
    state.activeDoc = doc;
    state.currentPage = 1;
    state.selectedBlockId = null;
    state.pulseBlockId = null;

    renderSidebarDocs();
    renderTopbar();
    renderLayoutViewer();
    renderSummary();
    renderStructuredData();
    renderSuggestedPrompts();
    loadQaHistory();

    if (switchToTab) switchTab(switchToTab);
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderTopbar() {
  const d = state.activeDoc;
  if (!d) {
    $("activeDocTitle").textContent = "Upload Documents to Begin";
    $("activeDocMeta").textContent = "Uses LayoutLMv3 multimodal layout processing locally • Zero external APIs";
    $("topbarActions").hidden = true;
    return;
  }
  $("activeDocTitle").textContent = d.title;
  $("activeDocMeta").innerHTML = `
    ${d.page_count} page(s) &bull; ${d.total_words} words &bull;
    Layout: <code>${escapeHtml(d.layout_model_used)}</code> &bull;
    OCR: <code>${escapeHtml((d.ocr_engines_used || []).join(", "))}</code> &bull;
    ${d.processing_time_sec}s
  `;
  $("topbarActions").hidden = false;

  const base = `/api/documents/${encodeURIComponent(d.doc_id)}/export`;
  $("exportJsonBtn").href = `${base}/json`;
  $("exportCsvBtn").href = `${base}/csv`;
  $("exportMdBtn").href = `${base}/markdown`;
  $("dataJsonDl").href = `${base}/json`;
  $("dataCsvDl").href = `${base}/csv`;
  $("dataKvCsvDl").href = `${base}/kv_csv`;
  $("dataMdDl").href = `${base}/markdown`;
}

$("refreshDocsBtn").addEventListener("click", () => loadDocumentList($("docSearchInput").value));
$("docSearchInput").addEventListener("input", (e) => loadDocumentList(e.target.value));

$("deleteDocBtn").addEventListener("click", async () => {
  if (!state.activeDoc) return;
  if (!confirm(`Delete "${state.activeDoc.title}" and all stored structured exports?`)) return;
  try {
    await apiFetch(`/api/documents/${encodeURIComponent(state.activeDoc.doc_id)}`, { method: "DELETE" });
    toast("Document deleted.", "success");
    state.activeDoc = null;
    renderTopbar();
    await loadDocumentList();
    renderLayoutViewer();
    renderSummary();
    renderStructuredData();
  } catch (err) {
    toast(err.message, "error");
  }
});

/* -------------------------------------------------------------------------
 * Upload & Process
 * ------------------------------------------------------------------------- */
const dropzone = $("dropzone");
const fileInput = $("fileInput");

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  addFilesToQueue(e.dataTransfer.files);
});
fileInput.addEventListener("change", (e) => {
  addFilesToQueue(e.target.files);
  fileInput.value = "";
});

function addFilesToQueue(fileList) {
  for (const f of fileList) {
    if (!state.queuedFiles.some((q) => q.name === f.name && q.size === f.size)) {
      state.queuedFiles.push(f);
    }
  }
  renderQueuedFiles();
}

function renderQueuedFiles() {
  const list = $("selectedFilesList");
  if (!state.queuedFiles.length) {
    list.innerHTML = "";
    $("processBtn").disabled = true;
    $("clearFilesBtn").hidden = true;
    return;
  }
  $("processBtn").disabled = false;
  $("clearFilesBtn").hidden = false;
  list.innerHTML = state.queuedFiles
    .map(
      (f, i) => `
      <div class="file-chip">
        <span><strong>${escapeHtml(f.name)}</strong> <span class="muted">(${(f.size / 1024).toFixed(1)} KB)</span></span>
        <button data-idx="${i}" title="Remove">&times;</button>
      </div>`
    )
    .join("");
  list.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      state.queuedFiles.splice(Number(b.dataset.idx), 1);
      renderQueuedFiles();
    });
  });
}

$("clearFilesBtn").addEventListener("click", () => {
  state.queuedFiles = [];
  renderQueuedFiles();
});

$("processBtn").addEventListener("click", async () => {
  if (!state.queuedFiles.length) return;
  const formData = new FormData();
  state.queuedFiles.forEach((f) => formData.append("files", f));
  formData.append("title", $("docTitleInput").value.trim());
  formData.append("run_layoutlmv3", $("runLayoutCheckbox").checked ? "true" : "false");

  $("processBtn").disabled = true;
  $("progressPanel").hidden = false;
  $("progressTitle").textContent = `Processing ${state.queuedFiles.length} file(s) with OCR + LayoutLMv3...`;

  try {
    const doc = await apiFetch("/api/documents/process", {
      method: "POST",
      body: formData,
    });
    state.queuedFiles = [];
    $("docTitleInput").value = "";
    renderQueuedFiles();
    state.activeDoc = doc;
    state.currentPage = 1;
    state.selectedBlockId = null;
    await loadDocumentList();
    renderTopbar();
    renderLayoutViewer();
    renderSummary();
    renderStructuredData();
    toast(`Processed "${doc.title}" (${doc.page_count} page(s)) in ${doc.processing_time_sec}s!`, "success");
    switchTab("layout");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    $("progressPanel").hidden = true;
    $("processBtn").disabled = state.queuedFiles.length === 0;
  }
});

/* -------------------------------------------------------------------------
 * Layout Viewer (Interactive Bounding-Box Overlay)
 * ------------------------------------------------------------------------- */
function getCurrentPageObj() {
  if (!state.activeDoc || !state.activeDoc.pages.length) return null;
  return (
    state.activeDoc.pages.find((p) => p.page_number === state.currentPage) ||
    state.activeDoc.pages[0]
  );
}

function renderLayoutViewer() {
  const stage = $("imageStage");
  const doc = state.activeDoc;
  if (!doc || !doc.pages.length) {
    stage.innerHTML = `<div class="empty-state">Upload or select a document to inspect its LayoutLMv3 layout overlay.</div>`;
    $("pageIndicator").textContent = "Page 0 / 0";
    $("layoutStatsBox").innerHTML = "";
    $("blocksList").innerHTML = "";
    return;
  }

  const page = getCurrentPageObj();
  state.currentPage = page.page_number;
  $("pageIndicator").textContent = `Page ${page.page_number} / ${doc.pages.length}`;
  $("prevPageBtn").disabled = page.page_number <= 1;
  $("nextPageBtn").disabled = page.page_number >= doc.pages.length;

  const overlayMode = $("overlayModeSelect").value;
  const typeFilter = $("blockTypeFilter").value;
  const imgUrl = `/api/documents/${encodeURIComponent(doc.doc_id)}/pages/${page.page_number}/image`;

  const w = Math.max(1, page.width);
  const h = Math.max(1, page.height);

  let boxesHtml = "";
  if (overlayMode === "tokens" || overlayMode === "both") {
    boxesHtml += (page.tokens || [])
      .map((t) => {
        const left = (t.bbox[0] / w) * 100;
        const top = (t.bbox[1] / h) * 100;
        const bw = ((t.bbox[2] - t.bbox[0]) / w) * 100;
        const bh = ((t.bbox[3] - t.bbox[1]) / h) * 100;
        return `<div class="bbox-rect token-box" style="left:${left}%;top:${top}%;width:${bw}%;height:${bh}%"></div>`;
      })
      .join("");
  }

  if (overlayMode === "blocks" || overlayMode === "both") {
    boxesHtml += (page.blocks || [])
      .filter((b) => typeFilter === "all" || b.block_type === typeFilter)
      .map((b) => {
        const left = (b.bbox[0] / w) * 100;
        const top = (b.bbox[1] / h) * 100;
        const bw = ((b.bbox[2] - b.bbox[0]) / w) * 100;
        const bh = ((b.bbox[3] - b.bbox[1]) / h) * 100;
        const sel = state.selectedBlockId === b.id ? "selected" : "";
        const pulse = state.pulseBlockId === b.id ? "pulse" : "";
        const entTag = b.entity_label ? ` [${b.entity_label}]` : "";
        return `
          <div class="bbox-rect type-${escapeHtml(b.block_type)} ${sel} ${pulse}"
               data-bid="${escapeHtml(b.id)}"
               style="left:${left}%;top:${top}%;width:${bw}%;height:${bh}%">
            <span class="bbox-tag">#${b.reading_order + 1} ${escapeHtml(b.block_type)}${escapeHtml(entTag)}</span>
          </div>`;
      })
      .join("");
  }

  stage.innerHTML = `
    <div class="page-wrap">
      <img src="${imgUrl}" alt="Page ${page.page_number}" />
      <div class="bbox-layer">${boxesHtml}</div>
    </div>
  `;

  stage.querySelectorAll(".bbox-rect[data-bid]").forEach((el) => {
    el.addEventListener("click", () => selectBlock(el.dataset.bid));
  });

  // LayoutLMv3 Telemetry
  const st = page.layoutlmv3_stats || {};
  $("layoutStatsBox").innerHTML = `
    <div class="stat-mini">
      <div class="stat-mini-label">LayoutLMv3</div>
      <div class="stat-mini-val">${page.layoutlmv3_processed ? '<span class="badge badge-ok">ACTIVE</span>' : '<span class="badge badge-warn">SKIPPED</span>'}</div>
    </div>
    <div class="stat-mini">
      <div class="stat-mini-label">OCR Engine</div>
      <div class="stat-mini-val">${escapeHtml(page.ocr_engine_used)}</div>
    </div>
    <div class="stat-mini">
      <div class="stat-mini-label">Hidden Dim / Patches</div>
      <div class="stat-mini-val">${st.hidden_dim || "-"} / ${st.visual_patch_tokens || "-"}</div>
    </div>
    <div class="stat-mini">
      <div class="stat-mini-label">Blocks / Words</div>
      <div class="stat-mini-val">${page.blocks.length} / ${page.word_count}</div>
    </div>
    <div class="stat-mini">
      <div class="stat-mini-label">Mean Emb Norm</div>
      <div class="stat-mini-val">${st.mean_embedding_norm || "-"}</div>
    </div>
    <div class="stat-mini">
      <div class="stat-mini-label">Chunks Encoded</div>
      <div class="stat-mini-val">${st.chunks_processed || 0}</div>
    </div>
  `;

  // Reading-order blocks list
  const blocksToList = (page.blocks || []).filter(
    (b) => typeFilter === "all" || b.block_type === typeFilter
  );
  $("blocksList").innerHTML = blocksToList
    .map((b) => {
      const sel = state.selectedBlockId === b.id ? "selected" : "";
      return `
        <div class="block-item ${sel}" data-bid="${escapeHtml(b.id)}">
          <div class="block-item-head">
            <span><strong>#${b.reading_order + 1}</strong> &bull; <span class="badge badge-info">${escapeHtml(b.block_type)}</span></span>
            <span class="muted">imp ${b.importance_score.toFixed(2)}</span>
          </div>
          <div class="block-item-text">${escapeHtml(b.text)}</div>
        </div>
      `;
    })
    .join("");

  $("blocksList").querySelectorAll(".block-item").forEach((el) => {
    el.addEventListener("click", () => selectBlock(el.dataset.bid));
  });

  renderSelectedBlockDetails();
}

function selectBlock(blockId) {
  state.selectedBlockId = blockId;
  state.pulseBlockId = null;
  document.querySelectorAll(".bbox-rect[data-bid]").forEach((el) => {
    el.classList.toggle("selected", el.dataset.bid === blockId);
  });
  document.querySelectorAll(".block-item").forEach((el) => {
    el.classList.toggle("selected", el.dataset.bid === blockId);
  });
  renderSelectedBlockDetails();
}

function renderSelectedBlockDetails() {
  const page = getCurrentPageObj();
  if (!page || !state.selectedBlockId) {
    $("selectedBlockHeading").textContent = "Click any box on the page";
    $("selectedBlockDetails").innerHTML =
      "Select a bounding box to inspect its reading order, 0–1000 LayoutLMv3 coordinates, confidence, and salience norm.";
    return;
  }
  const b = page.blocks.find((x) => x.id === state.selectedBlockId);
  if (!b) return;
  $("selectedBlockHeading").textContent = `Block #${b.reading_order + 1} — ${b.block_type.toUpperCase()}`;
  $("selectedBlockDetails").innerHTML = `
    <div><strong>Text:</strong> ${escapeHtml(b.text)}</div>
    <div class="mt-6"><strong>ID:</strong> <code>${escapeHtml(b.id)}</code> &bull; <strong>Col:</strong> ${b.column_index}</div>
    <div><strong>Pixel BBox:</strong> <code>[${b.bbox.join(", ")}]</code></div>
    <div><strong>LayoutLMv3 BBox (0–1000):</strong> <code>[${b.bbox_norm.join(", ")}]</code></div>
    <div><strong>Confidence:</strong> ${(b.confidence * 100).toFixed(1)}% &bull; <strong>Importance:</strong> ${b.importance_score.toFixed(3)}</div>
    <div><strong>LayoutLMv3 Norm:</strong> ${b.layoutlm_norm ?? "N/A"} ${b.entity_label ? `&bull; <strong>Entity:</strong> ${escapeHtml(b.entity_label)}` : ""}</div>
  `;
}

$("prevPageBtn").addEventListener("click", () => {
  if (state.currentPage > 1) {
    state.currentPage--;
    state.selectedBlockId = null;
    renderLayoutViewer();
  }
});
$("nextPageBtn").addEventListener("click", () => {
  if (state.activeDoc && state.currentPage < state.activeDoc.pages.length) {
    state.currentPage++;
    state.selectedBlockId = null;
    renderLayoutViewer();
  }
});
$("overlayModeSelect").addEventListener("change", renderLayoutViewer);
$("blockTypeFilter").addEventListener("change", renderLayoutViewer);

/* -------------------------------------------------------------------------
 * Summary
 * ------------------------------------------------------------------------- */
function renderSummary() {
  const d = state.activeDoc;
  if (!d || !d.summary) {
    $("summaryOverview").textContent = "Select a processed document to view its layout-aware summary.";
    $("summaryKeyPoints").innerHTML = "";
    $("summarySections").innerHTML = "";
    $("summaryMetadata").innerHTML = "";
    $("summaryModelLabel").textContent = "";
    return;
  }
  const s = d.summary;
  $("summaryModelLabel").innerHTML = `Model: <code>${escapeHtml(s.model_used)}</code> &bull; Method: <code>${escapeHtml(s.method)}</code>`;
  $("summaryOverview").textContent = s.overview || "No overview generated.";

  $("summaryKeyPoints").innerHTML = (s.key_points || []).length
    ? s.key_points.map((kp) => `<li>${escapeHtml(kp)}</li>`).join("")
    : `<li class="muted">No distinct key points extracted.</li>`;

  $("summarySections").innerHTML = (s.section_summaries || []).length
    ? s.section_summaries
        .map(
          (sec) => `
          <div class="section-card">
            <div class="section-card-head">
              <span>${escapeHtml(sec.section)}</span>
              <span class="badge badge-gray">Page ${sec.page}</span>
            </div>
            <div class="small muted">${escapeHtml(sec.summary)}</div>
          </div>`
        )
        .join("")
    : `<div class="muted small">No distinct section headers detected.</div>`;

  $("summaryMetadata").innerHTML = (s.metadata_highlights || []).length
    ? s.metadata_highlights
        .map(
          (m) => `<div class="kv-chip"><strong>${escapeHtml(m.key)}:</strong> ${escapeHtml(m.value)}</div>`
        )
        .join("")
    : `<div class="muted small">No key-value metadata detected.</div>`;
}

$("resummarizeBtn").addEventListener("click", async () => {
  if (!state.activeDoc) {
    toast("Select a document first.", "error");
    return;
  }
  const btn = $("resummarizeBtn");
  btn.disabled = true;
  btn.textContent = "Summarizing...";
  try {
    const summary = await apiFetch(
      `/api/documents/${encodeURIComponent(state.activeDoc.doc_id)}/summarize`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          style: $("summaryStyleSelect").value,
          max_sentences: Number($("summarySentencesInput").value || 5),
        }),
      }
    );
    state.activeDoc.summary = summary;
    renderSummary();
    toast("Summary regenerated!", "success");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Regenerate Summary";
  }
});

/* -------------------------------------------------------------------------
 * Question Answering (Human-Friendly Conversational UI)
 * ------------------------------------------------------------------------- */
function formatInlineMarkdown(raw) {
  let s = escapeHtml(raw);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return s;
}

function renderReadableAnswer(text) {
  const lines = String(text || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return "<p>No answer generated.</p>";

  let html = "";
  let inList = false;
  for (const line of lines) {
    if (line.startsWith("- ") || line.startsWith("• ")) {
      if (!inList) {
        html += `<ul class="qa-answer-list">`;
        inList = true;
      }
      html += `<li>${formatInlineMarkdown(line.slice(2))}</li>`;
    } else {
      if (inList) {
        html += `</ul>`;
        inList = false;
      }
      html += `<p>${formatInlineMarkdown(line)}</p>`;
    }
  }
  if (inList) html += `</ul>`;
  return html;
}

function confidenceLabel(conf) {
  const pct = Math.round((conf || 0) * 100);
  if (pct >= 80) return { label: "High confidence", cls: "high" };
  if (pct >= 55) return { label: "Good match", cls: "med" };
  if (pct > 0) return { label: "Best guess", cls: "low" };
  return { label: "Not found", cls: "low" };
}

function stripMarkdown(text) {
  return String(text || "").replace(/\*\*([^*]+)\*\*/g, "$1").replace(/\*([^*]+)\*/g, "$1");
}

function renderSuggestedPrompts() {
  const box = $("suggestedPrompts");
  if (!box) return;
  const doc = state.activeDoc;
  const combined = doc ? ((doc.title || "") + " " + (doc.combined_text || "")).toLowerCase() : "";
  const isInvoice = doc && (combined.includes("invoice") || combined.includes("sub-total") || combined.includes("subtotal"));

  const prompts = isInvoice
    ? [
        "What is this document?",
        "What is the total amount?",
        "Which products are listed?",
        "What is the invoice date?",
        "What is the tax breakdown?",
        "Who is listed?",
      ]
    : [
        "What is this document about?",
        "What are the key points?",
        "Who prepared this?",
        "What dates are mentioned?",
      ];

  box.innerHTML = prompts
    .map((p) => `<button type="button" class="chip" data-q="${escapeHtml(p)}">${escapeHtml(p)}</button>`)
    .join("");
  box.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("qaInput").value = c.dataset.q;
      $("qaForm").dispatchEvent(new Event("submit"));
    });
  });
}

function resetQaWelcome() {
  $("qaThread").innerHTML = `
    <div class="qa-welcome">
      <div class="qa-welcome-title">Ask anything about your document</div>
      <div class="qa-welcome-sub">Try a suggestion above or type a plain-English question like <em>"What is the total amount?"</em> or <em>"Which products are listed?"</em></div>
    </div>`;
}

$("newChatBtn").addEventListener("click", resetQaWelcome);

$("qaForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("qaInput").value.trim();
  if (!question) return;

  const scope = $("qaScopeSelect").value;
  let payload = { question, top_k: 3 };
  if (scope === "all") {
    if (!state.docs.length) {
      toast("Upload a document first.", "error");
      return;
    }
    payload.doc_ids = state.docs.map((d) => d.doc_id);
  } else {
    if (!state.activeDoc) {
      toast("Select or upload a document first.", "error");
      return;
    }
    payload.doc_id = state.activeDoc.doc_id;
  }

  const thread = $("qaThread");
  if (thread.querySelector(".qa-welcome") || thread.querySelector(".empty-state")) {
    thread.innerHTML = "";
  }

  const userDiv = document.createElement("div");
  userDiv.className = "qa-msg user";
  userDiv.textContent = question;
  thread.appendChild(userDiv);

  const waitDiv = document.createElement("div");
  waitDiv.className = "qa-msg assistant";
  waitDiv.innerHTML = `<div class="qa-typing"><div class="spinner" style="width:16px;height:16px;border-width:2px"></div> Reading document...</div>`;
  thread.appendChild(waitDiv);
  thread.scrollTop = thread.scrollHeight;

  $("qaInput").value = "";
  $("qaSubmitBtn").disabled = true;

  try {
    const resp = await apiFetch("/api/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const conf = confidenceLabel(resp.confidence);
    const cites = resp.citations || [];
    const citesHtml = cites
      .map(
        (c, i) => `
        <div class="citation-card" data-doc="${escapeHtml(resp.doc_id)}" data-page="${c.page_number}" data-bid="${escapeHtml(c.block_id)}">
          <div class="citation-head">
            <span>Source ${i + 1} &middot; Page ${c.page_number}</span>
            <span>Highlight on page &rarr;</span>
          </div>
          <div class="citation-snippet">${escapeHtml(c.snippet)}</div>
        </div>`
      )
      .join("");

    const sourceToggleHtml = cites.length
      ? `<button type="button" class="qa-action-btn toggle-sources-btn">&#9656; View source${cites.length > 1 ? `s (${cites.length})` : ""}</button>`
      : "";

    waitDiv.innerHTML = `
      <div class="qa-answer-text">${renderReadableAnswer(resp.answer)}</div>
      <div class="qa-footer-row">
        <div class="qa-footer-left">
          <span class="qa-conf-pill ${conf.cls}">${conf.label}</span>
          ${sourceToggleHtml}
        </div>
        <div class="qa-footer-right">
          <button type="button" class="qa-action-btn copy-answer-btn">Copy</button>
        </div>
      </div>
      ${cites.length ? `<div class="qa-sources-drawer" hidden>${citesHtml}</div>` : ""}
    `;

    const toggleBtn = waitDiv.querySelector(".toggle-sources-btn");
    const drawer = waitDiv.querySelector(".qa-sources-drawer");
    if (toggleBtn && drawer) {
      toggleBtn.addEventListener("click", () => {
        const opening = drawer.hidden;
        drawer.hidden = !opening;
        toggleBtn.classList.toggle("active", opening);
        toggleBtn.innerHTML = opening
          ? `&#9662; Hide source${cites.length > 1 ? `s (${cites.length})` : ""}`
          : `&#9656; View source${cites.length > 1 ? `s (${cites.length})` : ""}`;
        thread.scrollTop = thread.scrollHeight;
      });
    }

    const copyBtn = waitDiv.querySelector(".copy-answer-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(stripMarkdown(resp.answer));
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
        } catch (_) {
          toast("Could not copy automatically.", "error");
        }
      });
    }

    waitDiv.querySelectorAll(".citation-card").forEach((card) => {
      card.addEventListener("click", async () => {
        const docId = card.dataset.doc;
        const pageNum = Number(card.dataset.page);
        const bid = card.dataset.bid;
        if (!state.activeDoc || state.activeDoc.doc_id !== docId) {
          await selectDocument(docId);
        }
        state.currentPage = pageNum;
        state.selectedBlockId = bid;
        state.pulseBlockId = bid;
        switchTab("layout");
        renderLayoutViewer();
      });
    });

    loadQaHistory();
  } catch (err) {
    waitDiv.innerHTML = `<div class="qa-answer-text" style="color:#dc2626">${escapeHtml(err.message)}</div>`;
  } finally {
    $("qaSubmitBtn").disabled = false;
    thread.scrollTop = thread.scrollHeight;
  }
});

async function loadQaHistory() {
  try {
    const q = state.activeDoc ? `?doc_id=${encodeURIComponent(state.activeDoc.doc_id)}&limit=12` : "?limit=12";
    const data = await apiFetch(`/api/qa/history${q}`);
    const list = $("qaHistoryList");
    if (!data.history || !data.history.length) {
      list.innerHTML = `<div class="muted small">No questions asked yet.</div>`;
      return;
    }
    list.innerHTML = data.history
      .map(
        (h) => `
        <div class="hist-item" data-q="${escapeHtml(h.question)}" title="Click to ask again">
          <div class="hist-q">${escapeHtml(h.question)}</div>
          <div class="hist-a">${escapeHtml(stripMarkdown(h.answer).slice(0, 110))}</div>
        </div>`
      )
      .join("");
    list.querySelectorAll(".hist-item").forEach((el) => {
      el.addEventListener("click", () => {
        $("qaInput").value = el.dataset.q;
        $("qaForm").dispatchEvent(new Event("submit"));
      });
    });
  } catch (_) {}
}

/* -------------------------------------------------------------------------
 * Structured Data Inspector
 * ------------------------------------------------------------------------- */
function renderStructuredData() {
  const d = state.activeDoc;
  if (!d) {
    $("kvTableWrap").innerHTML = `<div class="empty-state">No document selected.</div>`;
    $("tablesWrap").innerHTML = `<div class="empty-state">No document selected.</div>`;
    $("allBlocksTableWrap").innerHTML = `<div class="empty-state">No document selected.</div>`;
    $("rawJsonView").textContent = "Select a document to inspect its structured JSON output.";
    return;
  }

  // Key-Values
  if (d.key_values && d.key_values.length) {
    $("kvTableWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Page</th><th>Key</th><th>Value</th><th>BBox</th><th>Confidence</th></tr></thead>
        <tbody>
          ${d.key_values
            .map(
              (kv) => `
            <tr>
              <td>${kv.page_number}</td>
              <td><strong>${escapeHtml(kv.key)}</strong></td>
              <td>${escapeHtml(kv.value)}</td>
              <td><code>[${kv.bbox_norm.join(", ")}]</code></td>
              <td>${(kv.confidence * 100).toFixed(0)}%</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  } else {
    $("kvTableWrap").innerHTML = `<div class="empty-state">No structured key-value pairs detected.</div>`;
  }

  // Tables
  const allTables = d.pages.flatMap((p) => p.tables || []);
  if (allTables.length) {
    $("tablesWrap").innerHTML = allTables
      .map(
        (t) => `
        <div style="margin-bottom:16px">
          <h4>Table ${escapeHtml(t.table_id)} (Page ${t.page_number})</h4>
          <div class="table-wrap">
            <table class="data-table">
              <tbody>
                ${t.rows
                  .map(
                    (row, rIdx) =>
                      `<tr>${row
                        .map((cell) => (rIdx === 0 ? `<th>${escapeHtml(cell)}</th>` : `<td>${escapeHtml(cell)}</td>`))
                        .join("")}</tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>`
      )
      .join("");
  } else {
    $("tablesWrap").innerHTML = `<div class="empty-state">No multi-column table candidates detected.</div>`;
  }

  // All Blocks
  const allBlocks = d.pages.flatMap((p) => p.blocks || []);
  $("allBlocksTableWrap").innerHTML = `
    <table class="data-table">
      <thead><tr><th>Pg</th><th>Ord</th><th>Type</th><th>Text</th><th>Norm BBox (0–1000)</th><th>Imp</th><th>LMv3 Norm</th></tr></thead>
      <tbody>
        ${allBlocks
          .map(
            (b) => `
          <tr>
            <td>${b.page_number}</td>
            <td>${b.reading_order + 1}</td>
            <td><span class="badge badge-info">${escapeHtml(b.block_type)}</span></td>
            <td>${escapeHtml(b.text)}</td>
            <td><code>[${b.bbox_norm.join(", ")}]</code></td>
            <td>${b.importance_score.toFixed(2)}</td>
            <td>${b.layoutlm_norm ?? "-"}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;

  // Raw JSON (trim tokens for readability while full file is downloaded via JSON button)
  const previewObj = {
    ...d,
    pages: d.pages.map((p) => ({
      ...p,
      tokens: `[${(p.tokens || []).length} word tokens — click Download JSON for complete file]`,
    })),
  };
  $("rawJsonView").textContent = JSON.stringify(previewObj, null, 2);
}

/* -------------------------------------------------------------------------
 * Model Settings & Offline Status
 * ------------------------------------------------------------------------- */
async function loadSettings() {
  try {
    const s = await apiFetch("/api/settings/models");
    state.settings = s;

    // Sidebar badge
    const badge = $("offlineBadge");
    if (s.offline_mode) {
      badge.classList.remove("online");
      $("offlineBadgeText").textContent = `Offline Mode • ${s.device.toUpperCase()}`;
    } else {
      badge.classList.add("online");
      $("offlineBadgeText").textContent = `Online Allowed • ${s.device.toUpperCase()}`;
    }

    $("setOfflineMode").checked = !!s.offline_mode;
    $("setDevice").value = s.requested_device || "auto";

    fillSelect("setLayoutModel", s.catalog.layout_models, s.active.layout_model);
    fillSelect("setSumModel", s.catalog.summarization_models, s.active.summarization_model);
    fillSelect("setQaModel", s.catalog.qa_models, s.active.qa_model);

    const ocrSel = $("setOcrEngine");
    ocrSel.innerHTML = Object.entries(s.ocr_engines || {})
      .map(([k, label]) => `<option value="${escapeHtml(k)}">${escapeHtml(label)}</option>`)
      .join("");
    ocrSel.value = s.active.ocr_engine || "auto";

    $("setCustomLayout").value = (s.custom_models && s.custom_models.layout_model_id) || "";
    $("setCustomSum").value = (s.custom_models && s.custom_models.summarization_model_id) || "";
    $("setCustomQa").value = (s.custom_models && s.custom_models.qa_model_id) || "";

    // Upload info box
    $("uploadActiveModels").innerHTML = `
      <div><strong>Active Layout Model:</strong> <code>${escapeHtml(s.custom_models.layout_model_id || s.active.layout_model)}</code></div>
      <div><strong>Active Summarizer:</strong> <code>${escapeHtml(s.custom_models.summarization_model_id || s.active.summarization_model)}</code></div>
      <div><strong>Active QA Model:</strong> <code>${escapeHtml(s.custom_models.qa_model_id || s.active.qa_model)}</code></div>
      <div><strong>OCR Engine:</strong> <code>${escapeHtml(s.active.ocr_engine)}</code> &bull; <strong>Offline:</strong> ${s.offline_mode ? "ON" : "OFF"}</div>
    `;
    $("qaModelInfo").innerHTML = `
      Model: <code>${escapeHtml(s.custom_models.qa_model_id || s.active.qa_model)}</code><br/>
      Device: <code>${escapeHtml(s.device)}</code> &bull; Offline: <strong>${s.offline_mode ? "YES" : "NO"}</strong>
    `;

    // Cache status list
    const rows = [];
    for (const [catName, catObj] of [
      ["Layout", s.catalog.layout_models],
      ["Summary", s.catalog.summarization_models],
      ["QA", s.catalog.qa_models],
    ]) {
      for (const [, info] of Object.entries(catObj || {})) {
        rows.push(`
          <div class="cache-row">
            <div>
              <span class="badge badge-gray">${catName}</span>
              <strong style="margin-left:6px">${escapeHtml(info.label)}</strong>
              <div class="muted small"><code>${escapeHtml(info.model_id)}</code></div>
            </div>
            <span class="badge ${info.cached_offline ? "badge-ok" : "badge-warn"}">
              ${info.cached_offline ? "Offline Ready" : "Download Needed"}
            </span>
          </div>`);
      }
    }
    $("cacheStatusList").innerHTML = rows.join("");

    // OCR backend badges
    const ocrSt = s.ocr_status || {};
    $("ocrStatusList").innerHTML = Object.entries(ocrSt)
      .map(
        ([k, ok]) =>
          `<div class="kv-chip"><strong>${escapeHtml(k)}:</strong> <span class="badge ${ok ? "badge-ok" : "badge-warn"}">${ok ? "READY" : "MISSING"}</span></div>`
      )
      .join("");
  } catch (err) {
    toast(`Settings load failed: ${err.message}`, "error");
  }
}

function fillSelect(selectId, catalogObj, selectedKey) {
  const el = $(selectId);
  el.innerHTML = Object.entries(catalogObj || {})
    .map(([k, info]) => {
      const tag = info.cached_offline ? " [Offline Ready]" : " [Download First]";
      return `<option value="${escapeHtml(k)}">${escapeHtml(info.label + tag)}</option>`;
    })
    .join("");
  el.value = selectedKey;
}

$("settingsForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    offline_mode: $("setOfflineMode").checked,
    device: $("setDevice").value,
    layout_model: $("setLayoutModel").value,
    ocr_engine: $("setOcrEngine").value,
    summarization_model: $("setSumModel").value,
    qa_model: $("setQaModel").value,
    custom_layout_model_id: $("setCustomLayout").value.trim(),
    custom_summarization_model_id: $("setCustomSum").value.trim(),
    custom_qa_model_id: $("setCustomQa").value.trim(),
  };
  try {
    await apiFetch("/api/settings/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await loadSettings();
    toast("Model settings saved and applied!", "success");
  } catch (err) {
    toast(err.message, "error");
  }
});

$("clearCacheBtn").addEventListener("click", async () => {
  try {
    await apiFetch("/api/settings/models/clear-cache", { method: "POST" });
    toast("Model memory cache cleared.", "success");
    loadSettings();
  } catch (err) {
    toast(err.message, "error");
  }
});

/* -------------------------------------------------------------------------
 * Boot
 * ------------------------------------------------------------------------- */
(async function init() {
  await Promise.all([loadSettings(), loadDocumentList()]);
  renderSuggestedPrompts();
  if (state.docs.length > 0 && !state.activeDoc) {
    await selectDocument(state.docs[0].doc_id);
  }
})();
