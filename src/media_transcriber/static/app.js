const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"></use></svg>`;

const state = {
  capabilities: null,
  sessions: [],
  session: null,
  source: null,
  segments: [],
  jobs: [],
  peaks: [],
  view: localStorage.getItem("mtw:view") || "workspace",
  jobStatuses: new Map(),
  searchTimer: null,
  polling: null,
  lastTerminalRefresh: "",
  transcriptCompleteness: null,
  selectionVersion: 0, transcriptRequest: 0, jobsRequest: 0, recoveryRequest: 0, searchRequest: 0, editVersion: 0,
  drafts: new Map(), submittingSources: new Set(), lineages: [], recovery: [],
};

async function api(path, options = {}) {
  const init = { ...options, headers: { ...(options.headers || {}) } };
  if (init.body && !(init.body instanceof FormData) && typeof init.body !== "string") {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(init.body);
  }
  const response = await fetch(path, init);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      detail = payload.detail || payload.error || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  return type.includes("json") ? response.json() : response.text();
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatDuration(ms, withMillis = false) {
  if (ms == null || !Number.isFinite(Number(ms))) return "Unknown";
  const total = Math.max(0, Number(ms));
  const hours = Math.floor(total / 3600000);
  const minutes = Math.floor((total % 3600000) / 60000);
  const seconds = Math.floor((total % 60000) / 1000);
  const millis = Math.floor(total % 1000);
  if (withMillis) return `${String(hours).padStart(2,"0")}:${String(minutes).padStart(2,"0")}:${String(seconds).padStart(2,"0")}.${String(millis).padStart(3,"0")}`;
  if (hours) return `${hours}:${String(minutes).padStart(2,"0")}:${String(seconds).padStart(2,"0")}`;
  return `${minutes}:${String(seconds).padStart(2,"0")}`;
}

function formatBytes(bytes) {
  const value = Number(bytes || 0);
  if (!value) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(value) / Math.log(1024)));
  return `${(value / 1024 ** exponent).toFixed(exponent ? 1 : 0)} ${units[exponent]}`;
}

function relativeDate(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Unknown";
  const seconds = Math.round((date.getTime() - Date.now()) / 1000);
  const formatter = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
  const ranges = [[60,"second"],[60,"minute"],[24,"hour"],[7,"day"],[4.345,"week"],[12,"month"],[Infinity,"year"]];
  let amount = seconds;
  for (const [divisor, unit] of ranges) {
    if (Math.abs(amount) < divisor) return formatter.format(Math.round(amount), unit);
    amount /= divisor;
  }
}

function toast(title, message = "", kind = "info", timeout = 4400) {
  const node = document.createElement("div");
  node.className = `toast ${kind === "error" ? "error" : ""}`;
  node.innerHTML = `${icon(kind === "error" ? "x" : "check")}<div><strong>${escapeHtml(title)}</strong>${message ? `<p>${escapeHtml(message)}</p>` : ""}</div>`;
  $("#toastRegion").append(node);
  setTimeout(() => node.remove(), timeout);
}

async function bootstrap() {
  bindEvents();
  switchView(state.view);
  try {
    [state.capabilities, state.sessions] = await Promise.all([
      api("/api/capabilities"),
      api("/api/sessions"),
    ]);
    renderEngineOptions();
    renderSystem();
    const saved = localStorage.getItem("mtw:session");
    const selected = state.sessions.find((session) => session.id === saved) || state.sessions[0];
    if (selected) await selectSession(selected.id);
    renderSessions();
    renderExports();
    updateConnectionStatus();
    await refreshJobs();
    startPolling();
  } catch (error) {
    console.error(error);
    toast("Could not start the workbench", error.message, "error", 9000);
    $("#footerStatus").textContent = "Backend unavailable";
  }
}

function bindEvents() {
  $$(".nav-item").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));
  $("#newSessionButton").addEventListener("click", openSessionDialog);
  $("#newSessionIcon").addEventListener("click", openSessionDialog);
  $("#sessionForm").addEventListener("submit", createSession);
  $("#fileInput").addEventListener("change", (event) => importFiles(event.target.files));
  $("#refreshSources").addEventListener("click", refreshSession);
  $("#refreshTranscript").addEventListener("click", loadTranscript);
  $("#transcribeButton").addEventListener("click", startTranscription);
  $("#refreshJobs").addEventListener("click", refreshJobs);
  $("#cancelActiveJob").addEventListener("click", cancelActiveJob);
  $("#copyTranscript").addEventListener("click", copyTranscript);
  $("#refreshProcesses").addEventListener("click", refreshProcesses);
  $("#captureSourceType").addEventListener("change", updateCaptureTargetFields);
  $("#startCapture").addEventListener("click", startCapture);
  $("#refreshSystem").addEventListener("click", refreshCapabilities);
  $("#sourceMenu").addEventListener("click", showSourceMenu);
  $("#mobileMenu").addEventListener("click", () => $("#app").classList.toggle("nav-open"));

  $("#sessionTitle").addEventListener("blur", updateSessionTitle);
  $("#sessionTitle").addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); event.currentTarget.blur(); }
  });

  $("#transcriptSearch").addEventListener("input", (event) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => searchTranscript(event.target.value), 240);
  });

  const dropzone = $("#sourceDropzone");
  ["dragenter", "dragover"].forEach((name) => dropzone.addEventListener(name, (event) => {
    event.preventDefault(); dropzone.classList.add("is-dragging");
  }));
  ["dragleave", "drop"].forEach((name) => dropzone.addEventListener(name, (event) => {
    event.preventDefault(); dropzone.classList.remove("is-dragging");
  }));
  dropzone.addEventListener("drop", (event) => importFiles(event.dataTransfer.files));

  $("#playButton").addEventListener("click", togglePlayback);
  $("#playbackRate").addEventListener("change", (event) => { $("#audioPlayer").playbackRate = Number(event.target.value); });
  $("#seekBar").addEventListener("input", (event) => {
    const player = $("#audioPlayer");
    if (Number.isFinite(player.duration)) player.currentTime = player.duration * Number(event.target.value) / 1000;
  });
  const player = $("#audioPlayer");
  player.addEventListener("timeupdate", updateTransport);
  player.addEventListener("durationchange", updateTransport);
  player.addEventListener("play", () => $("#playButton").innerHTML = icon("stop"));
  player.addEventListener("pause", () => $("#playButton").innerHTML = icon("play"));
  player.addEventListener("ended", () => $("#playButton").innerHTML = icon("play"));

  $("#sourceList").addEventListener("click", (event) => {
    const row = event.target.closest("[data-source-id]");
    if (row) selectSource(row.dataset.sourceId);
  });
  $("#sessionList").addEventListener("click", (event) => {
    const row = event.target.closest("[data-session-id]");
    if (row) selectSession(row.dataset.sessionId);
  });
  $("#transcriptList").addEventListener("click", (event) => {
    const time = event.target.closest(".transcript-time");
    if (time) seekTo(Number(time.dataset.time));
  });
  $("#transcriptList").addEventListener("input", rememberDraft);
  $("#transcriptList").addEventListener("focusout", saveEditedSegment);
  $("#sourceRecovery").addEventListener("click", (event) => {
    const button = event.target.closest("[data-lineage-action]");
    if (button) runLineageAction(button.dataset.sourceId, button.dataset.lineageId, button.dataset.lineageAction);
  });
  $("#activeCaptures").addEventListener("click", (event) => {
    const button = event.target.closest("[data-stop-capture]");
    if (button) stopCapture(button.dataset.stopCapture);
  });
  $("#jobsTable").addEventListener("click", (event) => {
    const button = event.target.closest("[data-cancel-job]");
    if (button) cancelJob(button.dataset.cancelJob);
    const recovery = event.target.closest("[data-recover-job]");
    if (recovery) recoverJob(recovery.dataset.recoverJob);
  });

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "o") { event.preventDefault(); $("#fileInput").click(); }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "n") { event.preventDefault(); openSessionDialog(); }
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); startTranscription(); }
    if (event.key === "/" && !["INPUT","TEXTAREA"].includes(document.activeElement?.tagName)) { event.preventDefault(); $("#transcriptSearch").focus(); }
    if (event.key === "Escape") $("#app").classList.remove("nav-open");
  });

  window.addEventListener("resize", () => drawWaveform(state.peaks));
}

function switchView(view) {
  state.view = view;
  localStorage.setItem("mtw:view", view);
  $$(".nav-item").forEach((button) => button.classList.toggle("is-active", button.dataset.view === view));
  $$(".view").forEach((node) => node.classList.remove("is-visible"));
  $(`#${view}View`)?.classList.add("is-visible");
  $("#app").classList.remove("nav-open");
  if (view === "jobs") refreshJobs();
  if (view === "capture") refreshProcesses();
  if (view === "system") refreshCapabilities();
}

function openSessionDialog() {
  $("#newSessionTitle").value = "";
  $("#sessionDialog").showModal();
  setTimeout(() => $("#newSessionTitle").focus(), 30);
}

async function createSession(event) {
  event.preventDefault();
  const title = $("#newSessionTitle").value.trim();
  if (!title) return;
  const button = $("#createSessionSubmit");
  button.disabled = true;
  try {
    const session = await api("/api/sessions", { method: "POST", body: { title } });
    $("#sessionDialog").close();
    await loadSessions();
    await selectSession(session.id);
    toast("Session created", title);
  } catch (error) {
    toast("Could not create session", error.message, "error");
  } finally { button.disabled = false; }
}

async function loadSessions() {
  state.sessions = await api("/api/sessions");
  renderSessions();
}

function renderSessions() {
  const container = $("#sessionList");
  if (!state.sessions.length) {
    container.innerHTML = `<div class="transcript-empty"><p>No sessions yet.</p></div>`;
    return;
  }
  container.innerHTML = state.sessions.map((session) => `
    <button class="session-row ${state.session?.id === session.id ? "is-active" : ""}" data-session-id="${session.id}">
      <span class="session-glyph">${escapeHtml(session.title.slice(0,1).toUpperCase())}</span>
      <span><strong>${escapeHtml(session.title)}</strong><small>${session.source_count || 0} sources · ${session.segment_count || 0} segments</small></span>
    </button>`).join("");
}

async function selectSession(sessionId) {
  const version = ++state.selectionVersion;
  state.source = null; state.session = null; state.segments = [];
  state.transcriptCompleteness = null; state.lineages = []; state.recovery = [];
  const session = await api(`/api/sessions/${sessionId}`);
  if (version !== state.selectionVersion) return;
  state.session = session;
  localStorage.setItem("mtw:session", sessionId);
  $("#sessionTitle").value = state.session.title;
  updateSessionMeta();
  renderSessions();
  renderSources();
  renderExports();
  state.jobs = state.session.jobs || [];
  renderJobs();
  const savedSource = localStorage.getItem(`mtw:source:${sessionId}`);
  const selected = state.session.sources.find((source) => source.id === savedSource) || state.session.sources[0] || null;
  await selectSource(selected?.id || null);
}

async function refreshSession() {
  if (!state.session) return;
  const version = state.selectionVersion, sessionId = state.session.id, sourceId = state.source?.id;
  const session = await api(`/api/sessions/${sessionId}`);
  if (version !== state.selectionVersion) return;
  state.session = session;
  state.source = session.sources.find((source) => source.id === sourceId) || null;
  renderSources(); updateSessionMeta(); renderSourceHeader();
  await loadTranscript();
}

function updateSessionMeta() {
  if (!state.session) return;
  const sources = state.session.sources?.length || 0;
  const segments = state.session.segment_count || 0;
  $("#sessionMeta").textContent = `${sources} isolated source${sources === 1 ? "" : "s"} · ${segments} transcript segment${segments === 1 ? "" : "s"} · updated ${relativeDate(state.session.updated_at)}`;
}

async function updateSessionTitle() {
  if (!state.session) return;
  const title = $("#sessionTitle").value.trim();
  if (!title || title === state.session.title) { $("#sessionTitle").value = state.session.title; return; }
  const version = state.selectionVersion, sessionId = state.session.id;
  try {
    const updated = await api(`/api/sessions/${state.session.id}`, { method: "PATCH", body: { title } });
    if (version !== state.selectionVersion) return;
    state.session = updated;
    await loadSessions();
    renderExports();
  } catch (error) {
    if (version !== state.selectionVersion) return;
    $("#sessionTitle").value = state.session.title;
    toast("Could not rename session", error.message, "error");
  }
}

function renderSources() {
  const container = $("#sourceList");
  const sources = state.session?.sources || [];
  if (!sources.length) {
    container.innerHTML = `<div class="transcript-empty" style="min-height:90px"><p>No sources imported.</p></div>`;
    return;
  }
  container.innerHTML = sources.map((source) => {
    const hasVideo = Boolean(source.metadata?.has_video);
    const kindIcon = source.kind === "application" ? "app" : hasVideo ? "video" : "file";
    const detail = [formatDuration(source.duration_ms), source.codec?.toUpperCase(), `${Number(source.playback_rate || 1).toFixed(2)}× map`].filter(Boolean).join(" · ");
    return `<button class="source-row ${state.source?.id === source.id ? "is-active" : ""}" data-source-id="${source.id}">
      <span class="source-type">${icon(kindIcon)}</span>
      <span><strong>${escapeHtml(source.name)}</strong><small>${escapeHtml(detail || source.kind)}</small></span>
      <span class="source-state ${escapeHtml(source.status)}" title="${escapeHtml(source.status)}"></span>
    </button>`;
  }).join("");
}

async function selectSource(sourceId, remember = true) {
  const version = ++state.selectionVersion;
  state.source = null; state.segments = []; state.peaks = [];
  state.transcriptCompleteness = null; state.lineages = []; state.recovery = [];
  $("#transcriptSearch").value = "";
  renderSources(); renderSourceHeader(); renderTranscript(); renderSourceDetails(); renderRecovery();
  if (!sourceId) { drawWaveform([]); return; }
  try {
    const source = await api(`/api/sources/${sourceId}`);
    if (version !== state.selectionVersion || source.session_id !== state.session?.id) return;
    state.source = source;
    if (remember) localStorage.setItem(`mtw:source:${state.session.id}`, sourceId);
    renderSources(); renderSourceHeader(); renderSourceDetails(); renderTranscript();
    $("#acquiredRate").value = String(source.playback_rate || 1);
    await Promise.all([loadTranscript(), loadPeaks(), refreshRecovery()]);
    if (version === state.selectionVersion) configurePlayer();
  } catch (error) {
    if (version === state.selectionVersion) toast("Could not open source", error.message, "error");
  }
}

function coverageText(value) {
  return value == null || !Number.isFinite(Number(value)) ? "Unknown" : `${(Number(value) * 100).toFixed(0)}%`;
}

function renderSourceHeader() {
  const source = state.source;
  if (!source) {
    $("#activeSourceName").textContent = "Select a source";
    $("#activeSourceMeta").textContent = "Import media or open the seeded demo.";
    $("#sourceKindIcon").innerHTML = icon("file");
    $("#playbackMapping").textContent = "1.00×";
    return;
  }
  const hasVideo = Boolean(source.metadata?.has_video);
  $("#activeSourceName").textContent = source.name;
  $("#activeSourceMeta").textContent = `${source.kind.replaceAll("_", " ")} · ${source.segment_count || 0} segments · ${source.status}`;
  $("#sourceKindIcon").innerHTML = icon(source.kind === "application" ? "app" : hasVideo ? "video" : "file");
  $("#playbackMapping").textContent = `${Number(source.playback_rate || 1).toFixed(2)}×`;
  $("#totalTime").textContent = formatDuration(source.duration_ms);
  const completeness = state.transcriptCompleteness?.sources?.find((item) => item.source_id === source.id);
  $("#coverageMetric").textContent = coverageText(completeness?.coverage);
}

function renderSourceDetails() {
  const source = state.source;
  const sourceCompleteness = state.transcriptCompleteness?.sources?.find(
    (item) => item.source_id === source?.id
  );
  const transcriptDetail = sourceCompleteness
    ? `${sourceCompleteness.completed_chunks}/${sourceCompleteness.total_chunks} chunks · ${coverageText(sourceCompleteness.coverage)} · ${sourceCompleteness.is_complete ? "complete" : sourceCompleteness.is_partial ? "partial" : sourceCompleteness.status}`
    : null;
  const entries = source ? [
    ["Format", source.metadata?.format || source.mime_type || "Unknown"],
    ["Capture duration", formatDuration(source.duration_ms)],
    ["Source span", formatDuration(sourceCompleteness?.source_duration_ms)],
    ...(transcriptDetail ? [["Transcript", transcriptDetail],
      ["Authoritative lineage", sourceCompleteness.lineage_id || "None"],
      ["Recognition", sourceCompleteness.status], ["Publication", sourceCompleteness.publication_status],
      ["Visible lineage", sourceCompleteness.published_lineage_id || "Untracked"],
      ["Chunks", `${sourceCompleteness.pending_chunks} pending · ${sourceCompleteness.running_chunks} running · ${sourceCompleteness.failed_chunks} failed · ${sourceCompleteness.cancelled_chunks} cancelled`]] : []),
    ["Audio", [source.codec?.toUpperCase(), source.sample_rate ? `${(source.sample_rate/1000).toFixed(source.sample_rate % 1000 ? 1 : 0)} kHz` : null, source.channels ? `${source.channels} ch` : null].filter(Boolean).join(" · ") || "Unknown"],
    ["Track", source.kind === "application" ? `PID ${source.process_id || "—"}` : source.original_name || source.name],
    ...(source.kind === "derived_channel" ? [["Physical channel", `${source.metadata?.channel_label || `Channel ${Number(source.metadata?.channel_index || 0) + 1}`} of ${source.metadata?.channel_count || "?"}`], ["Derived from", source.metadata?.parent_source_name || source.metadata?.parent_source_id || "Unknown source"]] : []),
    ["Storage", formatBytes(source.metadata?.size)],
    ["Source ID", source.id.slice(0, 12)],
  ] : [["Format","—"],["Duration","—"],["Audio","—"],["Track","—"]];
  $("#sourceDetails").innerHTML = entries.map(([term, value]) => `<div><dt>${escapeHtml(term)}</dt><dd title="${escapeHtml(value)}">${escapeHtml(value)}</dd></div>`).join("");
}

function hasDrafts(sourceId = state.source?.id) {
  return [...state.drafts.values()].some((draft) => draft.source_id === sourceId);
}

async function loadTranscript() {
  if (!state.session || !state.source) return;
  const version = state.selectionVersion, editVersion = state.editVersion, request = ++state.transcriptRequest;
  const query = new URLSearchParams({ limit: "5000", source_id: state.source.id });
  const payload = await api(`/api/sessions/${state.session.id}/transcript?${query}`);
  if (version !== state.selectionVersion || request !== state.transcriptRequest || editVersion !== state.editVersion) return;
  state.transcriptCompleteness = payload.completeness || null;
  renderSourceHeader(); renderSourceDetails(); renderRecovery();
  if (hasDrafts() || $("#transcriptList").contains(document.activeElement)) return;
  state.segments = payload.segments;
  const term = $("#transcriptSearch").value.trim();
  if (term) await searchTranscript(term);
  else renderTranscript();
}

function renderTranscript(segments = state.segments, searchTerm = "") {
  const drafts = [...state.drafts.values()].filter((draft) => draft.source_id === state.source?.id);
  segments = segments.map((segment) => state.drafts.get(segment.id) || segment);
  segments = [...segments, ...drafts.filter((draft) => !segments.some((segment) => segment.id === draft.id))];
  const container = $("#transcriptList");
  $("#segmentCount").textContent = `${segments.length} segment${segments.length === 1 ? "" : "s"}`;
  if (!segments.length) {
    container.innerHTML = `<div class="transcript-empty"><span class="empty-icon">${icon("wave")}</span><strong>No transcript for this source</strong><p>Select an engine and start transcription. The demo engine exercises the complete workflow without downloading a model.</p></div>`;
    return;
  }
  const matcher = searchTerm ? new RegExp(`(${escapeRegExp(searchTerm)})`, "ig") : null;
  container.innerHTML = segments.map((segment) => {
    const confidence = Number(segment.confidence);
    const confidenceClass = confidence >= .9 ? "good" : confidence >= .72 ? "medium" : "";
    let text = escapeHtml(segment.text);
    if (matcher) text = text.replace(matcher, `<mark class="search-highlight">$1</mark>`);
    return `<article class="transcript-row" data-segment-id="${segment.id}">
      <button class="transcript-time" data-time="${segment.capture_start_ms}" title="Seek to ${formatDuration(segment.source_start_ms, true)}">${formatDuration(segment.source_start_ms, true)}</button>
      <div class="transcript-speaker"><input value="${escapeHtml(segment.speaker || "")}" aria-label="Speaker label"></div>
      <div class="transcript-text" contenteditable="true" role="textbox" aria-label="Transcript text">${text}</div>
      <div class="transcript-confidence ${confidenceClass}" title="Confidence">${Number.isFinite(confidence) ? `${Math.round(confidence*100)}%` : "—"}</div>
    </article>`;
  }).join("");
}

function rememberDraft(event) {
  const row = event.target.closest("[data-segment-id]");
  if (!row) return;
  const current = state.segments.find((segment) => segment.id === row.dataset.segmentId) || state.drafts.get(row.dataset.segmentId);
  if (!current) return;
  state.drafts.set(current.id, { ...current, text: $(".transcript-text", row).innerText.trim(),
    speaker: $(".transcript-speaker input", row).value.trim() || null, draftVersion: ++state.editVersion });
}

async function saveEditedSegment(event) {
  const row = event.target.closest("[data-segment-id]");
  if (!row || !event.target.matches(".transcript-text, .transcript-speaker input")) return;
  const segmentId = row.dataset.segmentId, draft = state.drafts.get(segmentId), version = state.selectionVersion;
  if (!draft) return;
  try {
    const updated = await api(`/api/segments/${segmentId}`, { method: "PATCH", body: { text: draft.text, speaker: draft.speaker } });
    ++state.editVersion;
    if (state.drafts.get(segmentId)?.draftVersion === draft.draftVersion) state.drafts.delete(segmentId);
    if (version !== state.selectionVersion) return;
    const current = state.segments.find((segment) => segment.id === segmentId);
    if (current) Object.assign(current, updated);
    toast("Transcript correction saved", formatDuration(updated.source_start_ms, true), "info", 1800);
  } catch (error) {
    toast("Correction remains unsaved", error.message, "error");
  }
}

async function searchTranscript(query) {
  const term = query.trim();
  if (!state.session || hasDrafts()) return;
  if (!term) { renderTranscript(); return; }
  const version = state.selectionVersion, editVersion = state.editVersion, request = ++state.searchRequest;
  try {
    const payload = await api(`/api/sessions/${state.session.id}/search?q=${encodeURIComponent(term)}`);
    if (version !== state.selectionVersion || request !== state.searchRequest || editVersion !== state.editVersion ||
        $("#transcriptSearch").value.trim() !== term || hasDrafts() ||
        $("#transcriptList").contains(document.activeElement)) return;
    renderTranscript(payload.results.filter((segment) => segment.source_id === state.source?.id), term);
  } catch (error) {
    if (version === state.selectionVersion) toast("Search failed", error.message, "error");
  }
}

function escapeRegExp(value) { return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

async function loadPeaks() {
  const version = state.selectionVersion, sourceId = state.source?.id;
  if (!sourceId) return;
  let peaks = [];
  try { peaks = (await api(`/api/sources/${sourceId}/peaks?points=720`)).points || []; } catch (_) {}
  if (version !== state.selectionVersion) return;
  state.peaks = peaks; drawWaveform(peaks);
}

function drawWaveform(peaks) {
  const canvas = $("#waveform");
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * ratio));
  canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.clearRect(0, 0, rect.width, rect.height);
  $("#waveformEmpty").hidden = peaks.length > 0;
  if (!peaks.length) return;
  const center = rect.height / 2;
  const spacing = rect.width / peaks.length;
  const width = Math.max(1, spacing * .62);
  const gradient = ctx.createLinearGradient(0, 0, rect.width, 0);
  gradient.addColorStop(0, "rgba(56,189,248,.45)");
  gradient.addColorStop(.55, "rgba(125,211,252,.9)");
  gradient.addColorStop(1, "rgba(167,139,250,.58)");
  ctx.fillStyle = gradient;
  for (let index = 0; index < peaks.length; index++) {
    const magnitude = Math.max(2, peaks[index] * (rect.height * .43));
    const x = index * spacing;
    ctx.fillRect(x, center - magnitude, width, magnitude * 2);
  }
  ctx.strokeStyle = "rgba(255,255,255,.05)";
  ctx.beginPath(); ctx.moveTo(0, center + .5); ctx.lineTo(rect.width, center + .5); ctx.stroke();
}

function configurePlayer() {
  const player = $("#audioPlayer");
  player.pause();
  player.removeAttribute("src");
  if (state.source?.stored_path && !state.source.metadata?.demo) {
    player.src = `/api/sources/${state.source.id}/media`;
  }
  player.load();
  updateTransport();
}

async function togglePlayback() {
  const player = $("#audioPlayer");
  if (!player.src) { toast("No playable media", "The seeded transcript has no bundled copyrighted audio.", "error"); return; }
  try { player.paused ? await player.play() : player.pause(); }
  catch (error) { toast("Playback failed", error.message, "error"); }
}

function seekTo(captureMs) {
  const player = $("#audioPlayer");
  if (!player.src) return;
  player.currentTime = captureMs / 1000;
  player.play().catch(() => {});
}

function updateTransport() {
  const player = $("#audioPlayer");
  const captureMs = Number.isFinite(player.currentTime) ? player.currentTime * 1000 : 0;
  const sourceMs = captureMs * Number(state.source?.playback_rate || 1);
  $("#currentTime").textContent = formatDuration(captureMs);
  $("#captureClock").textContent = formatDuration(captureMs, true);
  $("#sourceClock").textContent = formatDuration(sourceMs, true);
  const duration = Number.isFinite(player.duration) ? player.duration : Number(state.source?.duration_ms || 0) / 1000;
  $("#totalTime").textContent = formatDuration(duration * 1000);
  $("#seekBar").value = duration ? String(Math.min(1000, player.currentTime / duration * 1000)) : "0";
  const playhead = $("#playhead");
  playhead.hidden = !duration || !state.peaks.length;
  if (!playhead.hidden) playhead.style.left = `${Math.min(100, player.currentTime / duration * 100)}%`;
}

async function importFiles(fileList) {
  const files = [...(fileList || [])];
  if (!files.length) return;
  if (!state.session) { toast("Create a session first", "Media needs a destination workspace.", "error"); return; }
  switchView("workspace");
  for (const file of files) {
    const body = new FormData(); body.append("file", file);
    toast("Import started", file.name, "info", 2200);
    try {
      const source = await api(`/api/sessions/${state.session.id}/sources/upload`, { method: "POST", body });
      await refreshSession();
      await selectSource(source.id);
      toast("Media imported", `${file.name} · ${formatDuration(source.duration_ms)}`);
    } catch (error) { toast(`Could not import ${file.name}`, error.message, "error", 8000); }
  }
  $("#fileInput").value = "";
}

function renderEngineOptions() {
  const select = $("#engineSelect");
  const engines = state.capabilities?.engines || [];
  select.innerHTML = engines.map((engine) => `<option value="${engine.name}" ${!engine.available && engine.name !== "demo" ? "disabled" : ""}>${engine.name}${engine.available ? "" : " — unavailable"}</option>`).join("");
  const preferred = engines.find((engine) => engine.name === "faster-whisper" && engine.available)?.name || "demo";
  select.value = localStorage.getItem("mtw:engine") || preferred;
  if (!select.selectedOptions[0] || select.selectedOptions[0].disabled) select.value = preferred;
  select.onchange = () => { localStorage.setItem("mtw:engine", select.value); updateEngineHelp(); };
  updateEngineHelp();
}

function updateEngineHelp() {
  const name = $("#engineSelect").value;
  const engine = state.capabilities?.engines?.find((entry) => entry.name === name);
  $("#transcribeHelp").textContent = engine?.detail || "Select a recognition engine.";
  $("#engineState").textContent = engine?.available ? "Available" : "Unavailable";
  $("#engineState").className = `status-chip ${engine?.available ? "success" : "danger"}`;
}

function transcriptionPayload() {
  const engine = $("#engineSelect").value;
  return {
    engine,
    model: $("#modelSelect").value,
    language: $("#languageInput").value.trim() || null,
    playback_rate: Number($("#acquiredRate").value || state.source.playback_rate || 1),
    normalize_speed: $("#normalizeSpeed").checked,
    vad_filter: $("#vadFilter").checked,
    diarize: false,
    compute_type: "auto",
    device: "auto",
    initial_prompt: $("#initialPrompt").value.trim() || null,
    chunk_duration_seconds: Number($("#chunkDuration").value || 900),
    chunk_overlap_seconds: Number($("#chunkOverlap").value || 10),
    max_chunk_attempts: Number($("#maxChunkAttempts").value || 2),
    resume: $("#resumeLineage").checked,
    force_new_lineage: $("#forceNewLineage").checked,
    retry_failed: $("#retryFailedChunks").checked,
    allow_manual_overwrite: false,
  };
}

function sourceBusy(sourceId) {
  return state.submittingSources.has(sourceId) ||
    state.jobs.some((job) => job.source_id === sourceId && ["queued", "running"].includes(job.status));
}

async function queueTranscription(sourceId, payload) {
  const job = await api(`/api/sources/${sourceId}/transcribe`, { method: "POST", body: payload });
  if (job.session_id === state.session?.id) {
    state.jobs.unshift(job); state.jobStatuses.set(job.id, job.status);
    renderJobs(); updateJobTray(); renderRecovery();
  }
  toast("Transcription queued", `${payload.engine} · ${payload.model}`);
  return job;
}

async function startTranscription() {
  const sourceId = state.source?.id;
  if (!sourceId || sourceBusy(sourceId)) return;
  const payload = transcriptionPayload(), button = $("#transcribeButton");
  state.submittingSources.add(sourceId); button.disabled = true;
  try { await queueTranscription(sourceId, payload); }
  catch (error) { toast("Could not start transcription", error.message, "error", 8000); }
  finally { state.submittingSources.delete(sourceId); button.disabled = false; renderRecovery(); }
}

function confirmReplacement(source, manualCount) {
  const dialog = $("#overwriteDialog");
  if (dialog.open) return Promise.resolve(false);
  $("#overwriteDescription").textContent = `Replace ${manualCount} current correction(s) for “${source.name}” (source ${source.id})? Lineage: ${source.lineage_id || "new"}. Later edits require preservation or another decision. Cancel is the safe default.`;
  dialog.returnValue = "cancel";
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "replace"), { once: true });
    dialog.showModal(); $("#cancelOverwrite").focus();
  });
}

function isCorrectionConflict(job) {
  const latestTerminal = state.jobs.find((item) => item.source_id === job.source_id &&
    ["completed", "failed", "cancelled"].includes(item.status));
  return latestTerminal?.id === job.id && job.status === "failed" && (job.result?.recovery_code === "manual_correction_conflict" || job.error?.includes("manual corrections"));
}

async function recoverJob(jobId) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (job && isCorrectionConflict(job)) await recoverSource(job.source_id, job.options, job.lineage_id);
}

async function recoverSource(sourceId, options, expectedLineageId = null) {
  if (sourceBusy(sourceId)) return;
  if (hasDrafts(sourceId)) { toast("Save corrections first", "Unsaved edits remain for this source.", "error"); return; }
  state.submittingSources.add(sourceId); renderJobs(); renderRecovery();
  try {
    const [source, decision] = await Promise.all([
      api(`/api/sources/${sourceId}`), api(`/api/sources/${sourceId}/overwrite-decision`)
    ]);
    if (expectedLineageId && decision.lineage_id !== expectedLineageId) {
      toast("Lineage superseded", "Use the authoritative lineage controls for this source.", "error"); return;
    }
    if (!await confirmReplacement({ ...source, lineage_id: decision.lineage_id }, decision.manual_count)) return;
    await queueTranscription(sourceId, { ...options, resume: true, force_new_lineage: false,
      allow_manual_overwrite: true, overwrite_revision: decision.revision });
  } catch (error) { toast("Could not recover transcript", error.message, "error", 8000); }
  finally { state.submittingSources.delete(sourceId); renderJobs(); renderRecovery(); }
}

async function refreshRecovery() {
  const sourceId = state.source?.id, version = state.selectionVersion, request = ++state.recoveryRequest;
  if (!sourceId) return;
  const [lineages, recovery] = await Promise.all([
    api(`/api/sources/${sourceId}/transcription-lineages`),
    api(`/api/transcription-recovery?source_id=${encodeURIComponent(sourceId)}`)
  ]);
  if (version !== state.selectionVersion || request !== state.recoveryRequest) return;
  state.lineages = lineages; state.recovery = recovery; renderRecovery();
}

function renderRecovery() {
  const container = $("#sourceRecovery");
  if (!container) return;
  const sourceId = state.source?.id, lineage = state.lineages.find((item) => item.is_authoritative);
  if (!sourceId || !lineage) { container.innerHTML = ""; return; }
  const disabled = sourceBusy(sourceId) ? "disabled" : "";
  const action = (name, label) => `<button class="button secondary" data-source-id="${escapeHtml(sourceId)}" data-lineage-id="${escapeHtml(lineage.id)}" data-lineage-action="${name}" ${disabled}>${label}</button>`;
  const conflict = state.recovery.find((item) => item.lineage_id === lineage.id && item.recovery_status === "blocked");
  container.innerHTML = `<p>${escapeHtml(lineage.id)} · ${escapeHtml(lineage.status)} · ${lineage.completed_chunks}/${lineage.total_chunks} chunks</p>
    ${conflict ? `<p>${escapeHtml(conflict.reason)}</p>` : ""}
    ${action("retry", "Resume / retry this lineage")}${action("cleanup", "Clean recognition cache")}
    ${conflict?.code === "manual_correction_conflict" ? action("overwrite", "Review correction replacement") : ""}`;
}

async function runLineageAction(sourceId, lineageId, action) {
  if (sourceBusy(sourceId)) return;
  if (action === "overwrite") {
    const lineage = state.lineages.find((item) => item.id === lineageId && item.source_id === sourceId);
    if (lineage) await recoverSource(sourceId, lineage.options, lineage.id);
    return;
  }
  state.submittingSources.add(sourceId); renderRecovery();
  try {
    const suffix = action === "cleanup" ? "cleanup-cache" : "retry-failed";
    const result = await api(`/api/transcription-lineages/${lineageId}/${suffix}`, { method: "POST" });
    if (result.job?.session_id === state.session?.id) state.jobs.unshift(result.job);
    toast(action === "cleanup" ? "Cache cleanup finished" : "Lineage queued",
      result.failed || result.rejected ? "Some cache paths remain; cleanup evidence was retained." : "");
    await refreshJobs();
  } catch (error) { toast("Recovery action failed", error.message, "error"); }
  finally { state.submittingSources.delete(sourceId); renderRecovery(); }
}

async function refreshJobs() {
  if (!state.session) return;
  const version = state.selectionVersion, request = ++state.jobsRequest;
  try {
    const jobs = await api(`/api/jobs?session_id=${state.session.id}&limit=500`);
    if (version !== state.selectionVersion || request !== state.jobsRequest) return;
    state.jobs = jobs;
    for (const job of jobs) state.jobStatuses.set(job.id, job.status);
    renderJobs(); updateJobTray(); renderRecovery();
    await Promise.all([refreshSession(), refreshRecovery()]);
  } catch (error) { console.warn("Job refresh failed", error); }
}

function renderJobs() {
  const container = $("#jobsTable");
  if (!container) return;
  const jobs = state.jobs || [];
  if (!jobs.length) { container.innerHTML = `<div class="transcript-empty"><strong>No jobs yet</strong><p>Transcription runs will appear here with timing, status, and result evidence.</p></div>`; return; }
  container.innerHTML = jobs.map((job) => {
    const source = state.session?.sources?.find((item) => item.id === job.source_id);
    const rtf = job.result?.real_time_factor;
    return `<div class="job-row">
      <div><strong>${escapeHtml(source?.name || "Source")}</strong><small>${relativeDate(job.created_at)}</small></div>
      <span class="job-status ${job.status}">${escapeHtml(job.status)}</span>
      <div><strong>${escapeHtml(job.message || job.job_type)}</strong><div class="inline-progress"><i style="width:${Math.round(Number(job.progress || 0)*100)}%"></i></div>${job.error ? `<small title="${escapeHtml(job.error)}">${escapeHtml(job.error)}</small>` : ""}</div>
      <div><strong>${escapeHtml(job.engine || "—")}</strong><small>${escapeHtml(job.options?.model || "")}</small></div>
      <div><strong>${rtf != null ? `${Number(rtf).toFixed(3)} RTF` : "—"}</strong><small>${job.result?.elapsed_seconds != null ? `${Number(job.result.elapsed_seconds).toFixed(1)} sec · ETA ${job.result.estimated_remaining_seconds == null ? "unknown" : Number(job.result.estimated_remaining_seconds).toFixed(1) + " sec"}` : "No timing yet"}</small></div>
      <div>${isCorrectionConflict(job) ? `<button class="button secondary" data-recover-job="${job.id}" ${sourceBusy(job.source_id) ? "disabled" : ""}>Review replacement</button>` : ""}${["queued","running"].includes(job.status) ? `<button class="icon-button compact" data-cancel-job="${job.id}" title="Cancel">${icon("x")}</button>` : ""}</div>
    </div>`;
  }).join("");
}

function updateJobTray() {
  const active = state.jobs.find((job) => ["running","queued"].includes(job.status));
  const count = state.jobs.filter((job) => ["running","queued"].includes(job.status)).length;
  $("#activeJobCount").hidden = count === 0; $("#activeJobCount").textContent = count;
  $("#jobTray").hidden = !active;
  if (!active) return;
  const source = state.session?.sources?.find((item) => item.id === active.source_id);
  $("#jobTray").dataset.jobId = active.id;
  $("#jobTrayTitle").textContent = source?.name || "Processing media";
  $("#jobTrayMessage").textContent = active.message || "Working";
  const percent = Math.round(Number(active.progress || 0) * 100);
  $("#jobProgressBar").style.width = `${percent}%`; $("#jobProgressText").textContent = `${percent}%`;
}

async function cancelActiveJob() {
  const id = $("#jobTray").dataset.jobId;
  if (id) await cancelJob(id);
}
async function cancelJob(id) {
  try { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); toast("Cancellation requested"); await refreshJobs(); }
  catch (error) { toast("Could not cancel job", error.message, "error"); }
}
function startPolling() { clearInterval(state.polling); state.polling = setInterval(refreshJobs, 1500); }

async function copyTranscript() {
  const text = state.segments.map((segment) => segment.text).join("\n\n");
  if (!text) { toast("Nothing to copy", "This source has no transcript yet.", "error"); return; }
  try { await navigator.clipboard.writeText(text); toast("Transcript copied", `${text.length.toLocaleString()} characters`); }
  catch (error) { toast("Clipboard unavailable", error.message, "error"); }
}

function renderExports() {
  const formats = [
    ["md","Markdown","Readable notes with source headings, speakers, and timestamps."],
    ["txt","Plain text","Clean transcript paragraphs without timing metadata."],
    ["srt","SRT subtitles","Numbered subtitle cues mapped to original-media time."],
    ["vtt","WebVTT captions","Browser-ready captions using normalized source timestamps."],
    ["json","Provenance JSON","Machine-readable segments, dual clocks, words, confidence, and model IDs."],
    ["csv","Analysis CSV","Session/source status rows and segment provenance for spreadsheets."],
  ];
  $("#exportGrid").innerHTML = formats.map(([format,title,description]) => `<article class="export-card"><span class="export-icon">${icon("export")}</span><h2>${title}</h2><p>${description}</p><a class="button secondary" ${state.session ? `href="/api/sessions/${state.session.id}/export?format=${format}"` : "aria-disabled=true"}>Download .${format}</a></article>`).join("");
}

async function refreshProcesses() {
  const processSelect = $("#processSelect");
  const deviceSelect = $("#deviceSelect");
  processSelect.innerHTML = `<option value="">Scanning processes…</option>`;
  deviceSelect.innerHTML = `<option value="">Scanning devices…</option>`;
  try {
    const [processPayload, devicePayload] = await Promise.all([
      api("/api/capture/processes"),
      api("/api/capture/devices"),
    ]);
    const processes = processPayload.processes || [];
    processSelect.innerHTML = `<option value="">Select an application process</option>` + processes.map((process) => `<option value="${process.pid}" data-name="${escapeHtml(process.name)}">${escapeHtml(process.name)} — ${escapeHtml(process.title || `PID ${process.pid}`)} (${process.pid})</option>`).join("");
    const devices = devicePayload.devices || [];
    deviceSelect.innerHTML = `<option value="">Select an audio endpoint</option>` + devices.map((device) => `<option value="${escapeHtml(device.id)}" data-name="${escapeHtml(device.name)}">${escapeHtml(device.name)} — ${escapeHtml(device.class || "Audio")}</option>`).join("");
    const capabilities = processPayload.capabilities || devicePayload.capabilities || {};
    const capable = capabilities.process_loopback || capabilities.device_capture;
    $("#captureCapability").textContent = capable ? "Backend available" : "Backend unavailable";
    $("#captureCapability").className = `status-chip ${capable ? "success" : "warning"}`;
    renderActiveCaptures(processPayload.active || devicePayload.active || []);
    updateCaptureTargetFields();
    processSelect.onchange = () => {
      const option = processSelect.selectedOptions[0];
      if (option?.dataset.name && !$("#captureName").value) $("#captureName").value = `${option.dataset.name} capture`;
    };
    deviceSelect.onchange = () => {
      const option = deviceSelect.selectedOptions[0];
      if (option?.dataset.name && !$("#captureName").value) $("#captureName").value = `${option.dataset.name} capture`;
    };
  } catch (error) {
    processSelect.innerHTML = `<option value="">Process scan failed</option>`;
    deviceSelect.innerHTML = `<option value="">Device scan failed</option>`;
    toast("Capture source scan failed", error.message, "error");
  }
}

function updateCaptureTargetFields() {
  const mode = $("#captureSourceType").value;
  $("#processTargetRow").hidden = mode !== "application";
  $("#processModeRow").hidden = mode !== "application";
  $("#deviceTargetRow").hidden = !["device_input", "device_output"].includes(mode);
  const placeholders = {
    application: "Edge audiobook",
    device_input: "USB microphone channel",
    device_output: "Speakers loopback",
    system_mix: "Default desktop mix",
  };
  $("#captureName").placeholder = placeholders[mode] || "Captured audio";
}

function renderActiveCaptures(active) {
  const container = $("#activeCaptures");
  if (!active.length) { container.innerHTML = `<div class="transcript-empty" style="min-height:180px"><span class="empty-icon">${icon("capture")}</span><strong>No active captures</strong><p>Start a Windows application capture to create an independent WAV source track.</p></div>`; return; }
  container.innerHTML = active.map((capture) => `<div class="active-capture-row"><span class="recording-dot"></span><div><strong>${escapeHtml((capture.source_mode || "application").replaceAll("_", " "))} audio</strong><small>Worker PID ${capture.pid} · ${escapeHtml(capture.output_path)}</small></div><button class="button secondary" data-stop-capture="${capture.id}">${icon("stop")}Stop</button></div>`).join("");
}

async function startCapture() {
  if (!state.session) return;
  const mode = $("#captureSourceType").value;
  const processId = Number($("#processSelect").value);
  const deviceId = $("#deviceSelect").value || null;
  const name = $("#captureName").value.trim();
  if (!name) { toast("Track name required", "Name the isolated source before recording.", "error"); return; }
  if (mode === "application" && !processId) { toast("Application process required", "Scan processes and select the application to isolate.", "error"); return; }
  if (["device_input", "device_output"].includes(mode) && !deviceId) { toast("Audio device required", "Scan devices and select an endpoint.", "error"); return; }
  const button = $("#startCapture"); button.disabled = true;
  try {
    await api("/api/capture/start", { method: "POST", body: {
      session_id: state.session.id, name, mode,
      process_id: mode === "application" ? processId : null,
      device_id: ["device_input", "device_output"].includes(mode) ? deviceId : null,
      include_process_tree: true, exclude_process: mode === "application" && $("#captureMode").value === "exclude",
      playback_rate: Number($("#captureRate").value),
    }});
    toast("Capture started", `${name} · ${mode.replaceAll("_", " ")}`); await refreshProcesses(); await refreshSession();
  } catch (error) { toast("Capture could not start", error.message, "error", 9000); }
  finally { button.disabled = false; }
}

async function stopCapture(sourceId) {
  try { const source = await api(`/api/capture/${sourceId}/stop`, { method: "POST" }); toast("Capture saved", `${source.name} · ${formatDuration(source.duration_ms)}`); await refreshProcesses(); await refreshSession(); }
  catch (error) { toast("Capture could not stop cleanly", error.message, "error", 9000); }
}

function renderSystem() {
  if (!state.capabilities) return;
  const cap = state.capabilities;
  const cards = [
    ["Media runtime", [
      ["FFmpeg", cap.ffmpeg, cap.ffmpeg ? "Media decoding and normalization available" : "Install FFmpeg and add it to PATH"],
      ["FFprobe", cap.ffprobe, cap.ffprobe ? "Media metadata inspection available" : "ffprobe is unavailable"],
      ["GStreamer", cap.gstreamer, cap.gstreamer ? "Live capture runtime detected" : "Optional Windows process capture dependency"],
    ]],
    ["Recognition engines", (cap.engines || []).map((engine) => [engine.name, engine.available, engine.detail])],
    ["Capture backend", [
      ["Windows process loopback", cap.capture?.process_loopback, cap.capture?.implementation || "gstreamer-wasapi2src"],
      ["Supported platform", cap.capture?.supported_platform, cap.platform],
    ]],
    ["Local storage", [
      ["Workspace", true, cap.data_dir],
      ["Export formats", true, (cap.export_formats || []).join(", ").toUpperCase()],
      ["Privacy boundary", true, "Loopback server; source media remains local"],
    ]],
  ];
  $("#systemGrid").innerHTML = cards.map(([title, rows]) => `<article class="system-card"><h2>${escapeHtml(title)}</h2>${rows.map(([name, available, detail]) => `<div class="system-row"><div><strong>${escapeHtml(name)}</strong><small title="${escapeHtml(detail)}">${escapeHtml(detail)}</small></div><span class="capability-indicator ${available ? "" : "no"}">${icon(available ? "check" : "x")}${available ? "Ready" : "Missing"}</span></div>`).join("")}</article>`).join("");
}
async function refreshCapabilities() {
  try { state.capabilities = await api("/api/capabilities"); renderEngineOptions(); renderSystem(); updateConnectionStatus(); }
  catch (error) { toast("Capability check failed", error.message, "error"); }
}
function updateConnectionStatus() { $("#footerStatus").textContent = state.capabilities?.data_dir || "Local database ready"; }

function showSourceMenu() {
  if (!state.source) { toast("No source selected"); return; }
  const existing = $("#sourcePopover"); if (existing) { existing.remove(); return; }
  const popover = document.createElement("div"); popover.id = "sourcePopover";
  const anchor = $("#sourceMenu").getBoundingClientRect();
  const popoverWidth = 224;
  const left = Math.max(12, Math.min(window.innerWidth - popoverWidth - 12, anchor.right - popoverWidth));
  const top = Math.min(window.innerHeight - 220, anchor.bottom + 8);
  Object.assign(popover.style, { position:"fixed", zIndex:"90", left:`${left}px`, top:`${Math.max(12, top)}px`, width:`${popoverWidth}px`, padding:"6px", border:"1px solid #263143", borderRadius:"9px", background:"#111722", boxShadow:"0 18px 50px rgba(0,0,0,.45)" });
  const canSplitChannels = Number(state.source.channels || 0) > 1 && state.source.stored_path && !state.source.metadata?.demo;
  popover.innerHTML = `<button class="nav-item" data-action="copy-id">${icon("copy")}<span>Copy source ID</span></button>${state.source.stored_path && !state.source.metadata?.demo ? `<a class="nav-item" style="text-decoration:none" href="/api/sources/${state.source.id}/media" target="_blank">${icon("play")}<span>Open media</span></a>` : ""}${canSplitChannels ? `<button class="nav-item" data-action="split-channels">${icon("source")}<span>Split physical channels</span></button>` : ""}<button class="nav-item" data-action="delete" style="color:var(--danger)">${icon("trash")}<span>Delete source</span></button>`;
  document.body.append(popover);
  popover.addEventListener("click", async (event) => {
    const action = event.target.closest("[data-action]")?.dataset.action;
    if (action === "copy-id") { await navigator.clipboard.writeText(state.source.id); toast("Source ID copied"); popover.remove(); }
    if (action === "split-channels") {
      const sourceId = state.source.id;
      popover.remove();
      toast("Splitting physical channels", `${state.source.channels} independent mono tracks`);
      try {
        const result = await api(`/api/sources/${sourceId}/split-channels`, { method:"POST" });
        await refreshSession();
        if (result.sources?.[0]) await selectSource(result.sources[0].id);
        toast("Channels isolated", `${result.channel_count} tracks ready · ${result.created_count} newly created`);
      } catch (error) { toast("Channel split failed", error.message, "error", 9000); }
    }
    if (action === "delete") {
      const name = state.source.name;
      if (confirm(`Delete “${name}” and its transcript? This cannot be undone.`)) {
        try { await api(`/api/sources/${state.source.id}`, { method:"DELETE" }); toast("Source deleted", name); popover.remove(); await refreshSession(); }
        catch (error) { toast("Could not delete source", error.message, "error"); }
      }
    }
  });
  setTimeout(() => document.addEventListener("click", function close(event) { if (!popover.contains(event.target) && event.target !== $("#sourceMenu")) { popover.remove(); document.removeEventListener("click", close); } }), 0);
}

bootstrap();
