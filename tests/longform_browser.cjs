const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");
const script = fs.readFileSync(process.argv[2], "utf8").replace(/\nbootstrap\(\);\s*$/, "");
const failed = { id: "job-A", source_id: "A", session_id: "S", status: "failed",
  error: "manual corrections cannot map", options: { engine: "demo", model: "small" },
  created_at: "2026-01-01T00:00:00Z", result: { recovery_code: "manual_correction_conflict" } };

function harness() {
  const nodes = new Map(), requests = [], local = new Map();
  let active = null;
  function node(id) {
    if (!nodes.has(id)) nodes.set(id, { innerHTML: "", textContent: "", value: "", hidden: false,
      disabled: false, dataset: {}, style: {}, open: false, returnValue: "",
      listeners: {}, contains: () => false, focus() { active = this; },
      addEventListener(name, fn) { this.listeners[name] = fn; },
      showModal() { this.open = true; },
      close(value) { if (value) this.returnValue = value; this.open = false; this.listeners.close?.(); }
    });
    return nodes.get(id);
  }
  const document = { querySelector: node, querySelectorAll: () => [],
    get activeElement() { return active; } };
  const context = vm.createContext({ document, window: {}, console, URLSearchParams, FormData,
    localStorage: { getItem: key => local.get(key), setItem: (key, value) => local.set(key, value) },
    setTimeout, clearTimeout, setInterval, clearInterval });
  vm.runInContext(script, context);
  vm.runInContext("toast = () => {}; drawWaveform = () => {}; configurePlayer = () => {};", context);
  const api = async (path, options = {}) => {
    requests.push({ path, ...options });
    if (options.method === "POST") return { id: "new-A", source_id: "A", session_id: "S", status: "queued" };
    if (path.endsWith("overwrite-decision")) return { revision: "approved-revision", manual_count: 1 };
    if (path.includes("transcription-lineages")) return [];
    if (path.includes("transcription-recovery")) return [];
    if (path.startsWith("/api/jobs")) return [structuredClone(failed)];
    if (path.includes("/transcript?")) return { segments: [], completeness: { sources: [] } };
    if (path.startsWith("/api/sessions/")) return {id:"S", sources:[{id:"B", name:"B", kind:"file"}]};
    return { id: path.split("/").at(-1), name: "Source A", session_id: "S", sources: [] };
  };
  context.mockApi = api;
  vm.runInContext("api = mockApi", context);
  const app = vm.runInContext("({ state, recoverJob, recoverSource, queueTranscription, sourceBusy, renderJobs, confirmReplacement, loadTranscript, refreshJobs, selectSource, selectSession, coverageText, runLineageAction, refreshRecovery })", context);
  app.state.session = { id: "S", sources: [{ id: "A", name: "Source A" }, { id: "B", name: "Source B" }] };
  app.state.source = { id: "B", session_id: "S", name: "B", kind: "file" };
  app.state.jobs = [structuredClone(failed)];
  return { ...app, node, requests, context, setApi(fn) { context.mockApi = fn; vm.runInContext("api = mockApi", context); } };
}
const flush = () => new Promise(resolve => setImmediate(resolve));

test("reconstructed failed job persists; recovery targets A while B selected; dismissal sends no POST", async () => {
  for (let reload = 0; reload < 2; reload++) {
    const app = harness();
    await app.refreshJobs();
    app.renderJobs();
    assert.match(app.node("#jobsTable").innerHTML, /data-recover-job="job-A"/);
    const pending = app.recoverJob("job-A");
    await flush();
    assert.equal(app.node("#overwriteDialog").open, true);
    assert.match(app.node("#overwriteDescription").textContent, /source A/);
    assert.equal(vm.runInContext("document.activeElement === document.querySelector('#cancelOverwrite')", app.context), true);
    app.node("#overwriteDialog").close();
    await pending;
    assert.equal(app.requests.filter(r => r.method === "POST").length, 0);
  }
});

test("confirmation posts A and exact revision; concurrent clicks cannot submit twice", async () => {
  const app = harness();
  const first = app.recoverJob("job-A");
  const second = app.recoverJob("job-A");
  await flush();
  app.node("#overwriteDialog").close("replace");
  await Promise.all([first, second]);
  const posts = app.requests.filter(r => r.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].path, "/api/sources/A/transcribe");
  assert.equal(posts[0].body.allow_manual_overwrite, true);
  assert.equal(posts[0].body.overwrite_revision, "approved-revision");
  assert.equal(posts[0].body.force_new_lineage, false);
});

test("active work on A disables A only; active B leaves A recovery enabled", async () => {
  const app = harness();
  app.state.jobs.push({ id: "active", source_id: "A", status: "running", created_at: failed.created_at });
  await app.recoverJob("job-A");
  assert.equal(app.requests.length, 0);
  app.renderJobs();
  assert.match(app.node("#jobsTable").innerHTML, /data-recover-job="job-A" disabled/);
  app.state.jobs[1].source_id = "B";
  assert.equal(app.sourceBusy("A"), false);
  const pending = app.recoverJob("job-A");
  await flush(); app.node("#overwriteDialog").close("replace"); await pending;
  assert.equal(app.requests.filter(r => r.method === "POST").length, 1);
});

test("running, failed and cancelled polling refresh accepted transcript", async () => {
  for (const status of ["running", "failed", "cancelled", "completed"]) {
    const app = harness();
    app.setApi(async path => {
      if (path.startsWith("/api/jobs")) return [{ ...failed, status }];
      if (path.includes("/transcript?")) return { segments: [{ id: "accepted", source_id: "B", text: "accepted partial", source_start_ms: 0 }], completeness: { sources: [] } };
      if (path.startsWith("/api/sessions/")) return {id:"S", sources:[{id:"B", name:"B", kind:"file"}]};
      return [];
    });
    await app.refreshJobs();
    assert.equal(app.state.segments[0].text, "accepted partial");
  }
});

test("stale transcript responses after source switch, and unsaved drafts, are never applied", async () => {
  const app = harness();
  let resolve;
  app.setApi(() => new Promise(r => { resolve = r; }));
  const pending = app.loadTranscript();
  app.state.selectionVersion++;
  app.state.source = { id: "A", session_id: "S", name: "A", kind: "file" };
  resolve({ segments: [{ id: "stale" }], completeness: {} });
  await pending;
  assert.equal(app.state.segments.length, 0);
  app.state.segments = [{ id: "kept", text: "unsaved" }];
  app.state.drafts.set("kept", { id: "kept", source_id: "A", text: "unsaved" });
  const draftPending = app.loadTranscript();
  resolve({ segments: [{ id: "new" }], completeness: {} });
  await draftPending;
  assert.equal(app.state.segments[0].text, "unsaved");
});

test("selection requests cannot apply after a later selection; 100% and unknown coverage", async () => {
  const app = harness(), pending = {};
  app.setApi(path => new Promise(resolve => { pending[path] = resolve; }));
  const selectingA = app.selectSource("A");
  const selectingB = app.selectSource("B");
  pending["/api/sources/A"]({ id: "A", session_id: "S", name: "A", kind: "file" });
  await selectingA;
  assert.equal(app.state.source, null);
  // End B without dependent reads, by invalidating it just as a session switch would.
  app.state.selectionVersion++;
  pending["/api/sources/B"]({ id: "B", session_id: "S", name: "B", kind: "file" });
  await selectingB;
  assert.equal(app.state.source, null);
  assert.equal(app.coverageText(1), "100%");
  assert.equal(app.coverageText(null), "Unknown");
  assert.equal(app.coverageText(0), "0%");
});

test("retry and cleanup bind the captured lineage across source changes", async () => {
  const app = harness();
  app.setApi(async (path, options = {}) => {
    app.requests.push({path, ...options});
    if (options.method === "POST") { app.state.selectionVersion++; app.state.source = {id:"B", name:"B", kind:"file"}; return {}; }
    if (path.includes("/transcript?")) return {segments: [], completeness: {sources: []}};
    if (path.startsWith("/api/sessions/")) return {id:"S", sources:[{id:"B", name:"B", kind:"file"}]};
    return [];
  });
  await app.runLineageAction("A", "lineage-A", "retry");
  await app.runLineageAction("A", "lineage-A", "cleanup");
  assert.deepEqual(app.requests.filter(r => r.method === "POST").map(r => r.path),
    ["/api/transcription-lineages/lineage-A/retry-failed", "/api/transcription-lineages/lineage-A/cleanup-cache"]);
});

test("resolved historical failures no longer offer destructive recovery", () => {
  const app = harness();
  app.state.jobs.unshift({...failed, id:"successful", status:"completed", created_at:"2026-01-02T00:00:00Z"});
  app.renderJobs();
  assert.doesNotMatch(app.node("#jobsTable").innerHTML, /data-recover-job/);
});
