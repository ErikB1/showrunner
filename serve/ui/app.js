// Showrunner studio UI: plain JavaScript, no build step, no external files.
// Talks to serve/api.py only through the routes in ROUTES (a test checks that each
// exists on the server).
"use strict";

const ROUTES = {
  listRuns: ["GET", "/runs"],
  startRun: ["POST", "/runs"],
  getRun: ["GET", "/runs/{run_id}"],
  answer: ["POST", "/runs/{run_id}/answer"],
  review: ["POST", "/runs/{run_id}/review"],
  continueRun: ["POST", "/runs/{run_id}/continue"],
  events: ["GET", "/runs/{run_id}/events"],
  keyframes: ["GET", "/runs/{run_id}/keyframes"],
  keyframe: ["GET", "/runs/{run_id}/keyframes/{shot_id}"],
  contactSheet: ["GET", "/runs/{run_id}/contact-sheet/"],
  video: ["GET", "/runs/{run_id}/video"],
};

// The typed events of kit/runtime/events.py (EventSource needs each name).
const EVENT_TYPES = [
  "run_started", "run_finished", "run_paused", "run_failed",
  "model_call_started", "model_delta", "model_stream_restarted", "model_call_finished",
  "tool_batch_started", "tool_call_started", "tool_call_finished",
  "approval_requested", "approval_decided", "budget_tripped",
  "context_cleared", "context_compacted", "loop_detected", "repair_applied",
  "media_job_started", "media_job_finished", "media_job_cache_hit", "media_job_failed",
  "score_recorded", "artifact_accepted",
];

const state = {
  runId: null,
  lastEventId: 0,
  source: null,
  view: null,
  refreshTimer: null,
  keyframesShown: null,
};

const $ = (id) => document.getElementById(id);

// --------------------------------------------------------------------------- HTTP

function url(name, params = {}, query = null) {
  let path = ROUTES[name][1].replace(/\{(\w+)\}/g, (_, key) => encodeURIComponent(params[key]));
  if (query) path += "?" + new URLSearchParams(query).toString();
  return path;
}

class ApiError extends Error {
  constructor(status, body) {
    super((body && (body.detail && typeof body.detail === "string" ? body.detail
      : JSON.stringify(body.detail))) || `HTTP ${status}`);
    this.status = status;
    this.body = body;
  }
}

async function call(name, params = {}, body = null, query = null) {
  const method = ROUTES[name][0];
  const init = { method, headers: { Accept: "application/json" } };
  if (body !== null) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(url(name, params, query), init);
  let data = null;
  try { data = await response.json(); } catch (_) { data = null; }
  if (!response.ok) throw new ApiError(response.status, data);
  return data;
}

// --------------------------------------------------------------------------- DOM

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function showError(text) {
  const box = $("run-error");
  box.textContent = text || "";
  box.hidden = !text;
}

// --------------------------------------------------------------------------- runs

async function loadRuns() {
  try {
    const { runs } = await call("listRuns", {}, null, { limit: 20 });
    const list = $("runs");
    list.replaceChildren(...runs.map((run) => el("li", {},
      el("a", { href: "#" + run.run_id }, run.run_id), " ",
      el("span", { class: "badge " + run.status }, run.status), " ",
      el("span", { class: "muted" }, run.request))));
    if (!runs.length) list.replaceChildren(el("li", { class: "muted" }, "none yet"));
  } catch (err) {
    $("runs").replaceChildren(el("li", { class: "error" }, err.message));
  }
}

function openRun(runId) {
  if (state.source) state.source.close();
  Object.assign(state, { runId, lastEventId: 0, source: null, view: null, keyframesShown: null });
  $("events").replaceChildren();
  $("keyframes-box").hidden = true;
  $("video-box").hidden = true;
  $("video").removeAttribute("src");
  $("pending").replaceChildren();
  showError("");
  $("run").hidden = false;
  $("run-title").textContent = runId;
  follow();
  refresh();
}

async function refresh() {
  clearTimeout(state.refreshTimer);
  state.refreshTimer = null;
  const runId = state.runId;
  try {
    const view = await call("getRun", { run_id: runId });
    if (runId !== state.runId) return;
    render(view);
  } catch (err) {
    showError(err.message);
  }
}

function refreshSoon() {
  if (state.refreshTimer === null) state.refreshTimer = setTimeout(refresh, 1500);
}

// --------------------------------------------------------------------------- events

function follow() {
  if (state.source) state.source.close();
  const runId = state.runId;
  const source = new EventSource(url("events", { run_id: runId }, { after: state.lastEventId }));
  state.source = source;
  $("stream-state").textContent = "(following)";
  for (const type of EVENT_TYPES) {
    source.addEventListener(type, (message) => {
      if (runId !== state.runId) return;
      state.lastEventId = Number(message.lastEventId) || state.lastEventId;
      addEvent(type, JSON.parse(message.data));
    });
  }
  source.addEventListener("end", (message) => {
    const end = JSON.parse(message.data);
    source.close();
    if (state.source === source) state.source = null;
    if (runId !== state.runId) return;
    state.lastEventId = end.last_event_id;
    $("stream-state").textContent = `(stream ended: ${end.status})`;
    refresh();
  });
  source.onerror = () => {
    if (source.readyState !== EventSource.CLOSED) $("stream-state").textContent = "(reconnecting)";
  };
}

function money(value) {
  return "$" + Number(value).toFixed(4).replace(/\.?0+$/, "");
}

function describe(type, e) {
  const who = e.agent || e.stage;
  switch (type) {
    case "run_started": return [`${who}: started on ${e.provider}/${e.model}`];
    case "run_finished": return [`${who}: done (${e.stop.reason}, ${e.turns} turn(s))`];
    case "run_paused": return [`${who}: paused, waiting for you`, "good"];
    case "run_failed": return [`${who}: failed: ${e.error.type}: ${e.error.message}`, "bad"];
    case "model_call_started": return [`${who}: model call, turn ${e.turn}`];
    case "model_call_finished": {
      const u = e.usage || {};
      const ms = e.latency_ms ? `, ${(e.latency_ms / 1000).toFixed(1)} s` : "";
      const bad = e.error ? `: ${e.error.type}` : "";
      return [`${who}: model answered (${u.input_tokens || 0} in / ${u.output_tokens || 0} out` +
        `${ms})${bad}`, e.error ? "bad" : ""];
    }
    case "tool_call_finished": return [`${who}: tool ${e.tool}: ${e.outcome}`, e.is_error ? "bad" : ""];
    case "approval_requested": return [`${who}: approval requested`];
    case "approval_decided": return [`${who}: approval decided`];
    case "budget_tripped": return [`${who}: budget reached (${e.where})`, "bad"];
    case "media_job_started": return [`${who}: ${e.kind} job started on ${e.model}`];
    case "media_job_finished": return [`${who}: ${e.kind} made (${money(e.cost)})`];
    case "media_job_cache_hit": return [`${who}: ${e.kind} from the job table ($0)`];
    case "media_job_failed": return [`${who}: ${e.kind} job failed: ${e.error.message}`, "bad"];
    case "score_recorded": {
      const s = e.scores || {};
      const parts = ["alignment", "aesthetic"].filter((k) => k in s)
        .map((k) => `${k} ${Number(s[k]).toFixed(3)}`);
      return [`${who}: scored ${e.artifact.slice(0, 8)} (${parts.join(", ")})`];
    }
    case "artifact_accepted":
      return [`${who}: ${e.subject}: keyframe accepted, ` +
        (e.passed ? "passed the gate" : "best failing candidate") + ` (attempt ${e.attempt})`,
        e.passed ? "good" : "bad"];
    default: return [`${who}: ${type.replace(/_/g, " ")}`];
  }
}

function addEvent(type, event) {
  if (type === "model_delta") return;
  const [text, cls] = describe(type, event);
  const list = $("events");
  const stick = list.scrollTop + list.clientHeight >= list.scrollHeight - 4;
  list.append(el("li", { class: cls || null, value: state.lastEventId }, text));
  if (stick) list.scrollTop = list.scrollHeight;
  refreshSoon();
}

// --------------------------------------------------------------------------- rendering

const STATUS_TEXT = {
  running: "running",
  waiting_for_answer: "waiting for your answer",
  waiting_for_review: "waiting for your review",
  waiting: "waiting",
  finished: "finished",
  stopped: "stopped",
  failed: "failed",
  busy: "busy (another process)",
};

function render(view) {
  state.view = view;
  $("run-status").className = "badge " + view.status;
  $("run-status").textContent = STATUS_TEXT[view.status] || view.status;
  const cost = view.cost;
  $("run-cost").textContent = cost
    ? `cost ${money(cost.dollars)} over ${cost.calls} call(s)` + (cost.complete ? "" : " (incomplete)")
    : "";
  $("run-request").textContent = view.request;
  showError(view.error || (view.status === "busy" ? view.busy : ""));
  $("pending").replaceChildren(renderPending(view));
  if (view.status === "running" && !state.source) follow();
  if (view.status === "finished" || (view.result && view.result.keyframes)) loadKeyframes();
  if (view.status === "finished") showVideo();
}

function renderPending(view) {
  const pause = view.pause;
  if (view.status === "waiting_for_answer" && pause) return renderQuestion(pause);
  if (view.status === "waiting_for_review" && pause) {
    return pause.type === "script_approval" ? renderScript(pause) : renderStoryboard(pause);
  }
  if (view.status === "stopped" || view.status === "failed") return renderContinue(view);
  if (view.status === "finished") return renderResult(view.result || {});
  if (view.status === "running") {
    const last = view.progress[view.progress.length - 1];
    return el("p", { class: "muted" }, "Working: " + (last || view.last_action || ""));
  }
  if (view.status === "waiting" && pause) {
    return el("p", {}, `The run waits at a pause this page cannot show (${pause.type}).`);
  }
  return el("span");
}

function renderQuestion(pause) {
  const input = el("textarea", { rows: 2, maxlength: 2000, required: true });
  const form = el("form", { class: "pending", onsubmit: (ev) => {
    ev.preventDefault();
    act("answer", { pause_id: pause.pause_id, answer: input.value }, form);
  } },
  el("div", { class: "muted" }, `Question ${pause.number} of at most ${pause.max_questions} ` +
    `(${pause.field})`),
  el("p", { class: "question" }, pause.question),
  pause.reason ? el("p", { class: "muted" }, "Asked again: " + pause.reason) : null,
  input,
  el("div", { class: "row" }, el("button", { type: "submit" }, "Answer")));
  setTimeout(() => input.focus(), 0);
  return form;
}

function reviewControls(pause) {
  const notes = el("textarea", { rows: 2, maxlength: 2000,
    placeholder: "What should change (for revise)" });
  const canRevise = (pause.decisions || []).includes("revise");
  const box = el("div", {});
  const decide = (decision) => {
    const body = { pause_id: pause.pause_id, decision };
    if (decision === "revise") {
      if (!notes.value.trim()) { showError("Say what should change before revising."); return; }
      body.notes = notes.value;
    }
    act("review", body, box);
  };
  box.append(
    canRevise ? notes : el("p", { class: "muted" }, "No revisions left at this gate."),
    el("div", { class: "row" },
      el("button", { type: "button", onclick: () => decide("approve") }, "Approve"),
      el("button", { type: "button", class: "secondary", disabled: !canRevise,
        onclick: () => decide("revise") }, "Revise")));
  return box;
}

function problems(list) {
  if (!list || !list.length) return null;
  return el("div", { class: "problems" }, "Open problems: ",
    el("ul", {}, list.map((p) => el("li", {}, p))));
}

function renderScript(pause) {
  const script = pause.script;
  return el("div", { class: "pending" },
    el("div", { class: "muted" }, `Script for approval: version ${pause.version}, ` +
      `${pause.total_duration_s} s of ${pause.target_duration_s} s; writer/critic: ` +
      `${pause.refine_outcome}; revisions left: ${pause.revisions_left}`),
    el("h3", {}, script.title),
    script.scenes.map((scene, i) => el("div", { class: "scene" },
      el("b", {}, `Scene ${i + 1} (${scene.duration_s} s)`),
      el("div", {}, "Visuals: " + scene.visuals),
      el("div", {}, "Narration: " + (scene.narration || "(none)")))),
    (pause.sources || []).length ? el("div", { class: "muted" }, "Sources: " +
      pause.sources.map((s) => `[${s.number}] ${s.title}`).join("; ")) : null,
    problems(pause.open_problems),
    reviewControls(pause));
}

function renderStoryboard(pause) {
  const board = pause.storyboard;
  const shots = board.shot_list.shots;
  return el("div", { class: "pending" },
    el("div", { class: "muted" }, `Storyboard for approval: version ${pause.version}, ` +
      `${shots.length} shots, ${pause.total_duration_s} s; continuity check ` +
      `${pause.continuity_passed ? "passed" : "NOT passed"} after ${pause.rounds} round(s); ` +
      `revisions left: ${pause.revisions_left}`),
    el("p", {}, "Style: " + board.bible.style),
    el("ul", {}, board.bible.characters.map((c) =>
      el("li", {}, el("b", {}, c.name), ` (${c.role}): ${c.look}`))),
    shots.map((shot) => el("div", { class: "shot" },
      el("b", {}, `${shot.id} (${shot.duration_s} s) `), shot.framing,
      el("div", {}, shot.action),
      el("div", { class: "muted" }, "Image prompt: " + shot.image_prompt))),
    problems(pause.open_problems),
    reviewControls(pause));
}

function renderContinue(view) {
  const dollars = el("input", { type: "number", min: 0, max: 20, step: "0.01",
    placeholder: "run's own" });
  const box = el("div", { class: "pending" },
    el("p", {}, view.status === "failed"
      ? "The last step failed; the run kept its last checkpoint."
      : "The last step did not finish."),
    el("div", { class: "row" },
      el("label", {}, "New dollar ceiling"), dollars,
      el("button", { type: "button", onclick: () => {
        const body = dollars.value ? { max_dollars: Number(dollars.value) } : {};
        act("continueRun", body, box);
      } }, "Continue")));
  return box;
}

function renderResult(result) {
  const kf = result.keyframes;
  return el("div", { class: "muted" },
    result.script ? `Script "${result.script.title}" (${result.script.scenes} scenes); ` : "",
    result.shots ? `${result.shots} shots; ` : "",
    kf ? `keyframes: ${kf.passed} passed, ${kf.failed} best failing, ` +
      `${kf.no_keyframe} without` : "",
    result.interview_complete === false ? "The interview ended without a complete brief." : "");
}

async function loadKeyframes() {
  const runId = state.runId;
  let data;
  try {
    data = await call("keyframes", { run_id: runId });
  } catch (err) {
    if (err.status !== 404) showError(err.message);
    return;
  }
  if (runId !== state.runId) return;
  const key = JSON.stringify(data.shots.map((s) => [s.id, s.digest, s.status]));
  if (state.keyframesShown === key) return;
  state.keyframesShown = key;
  $("keyframes-box").hidden = false;
  $("contact-sheet").href = url("contactSheet", { run_id: runId });
  $("keyframes-summary").textContent = `pass ${data.pass}: ${data.generated} image(s) ` +
    `generated, ${data.cache_hits} from the job table` +
    (data.budget_trip ? `; budget reached: ${data.budget_trip}` : "");
  $("keyframes").replaceChildren(...data.shots.map((shot) => el("div", { class: "frame" },
    shot.digest ? el("img", { src: url("keyframe", { run_id: runId, shot_id: shot.id }),
      alt: shot.prompt || shot.id, loading: "lazy" }) : null,
    el("div", {}, el("b", {}, shot.id), " ",
      el("span", { class: "badge " + shot.status }, shot.status.replace("_", " "))),
    el("div", { class: "muted" }, `attempt ${shot.attempt || "-"} of ${shot.attempts}` +
      (shot.alignment !== null ? `; alignment ${shot.alignment.toFixed(3)}` : "") +
      (shot.aesthetic !== null ? `; aesthetic ${shot.aesthetic.toFixed(2)}` : "")),
    shot.failures.length ? el("div", { class: "problems" }, shot.failures.join("; ")) : null)));
}

function showVideo() {
  const video = $("video");
  const src = url("video", { run_id: state.runId });
  if (video.getAttribute("src") === src) return;
  // the server answers 404 until the run has a finished video
  video.onloadedmetadata = () => { $("video-box").hidden = false; };
  video.onerror = () => { $("video-box").hidden = true; };
  video.src = src;
}

// --------------------------------------------------------------------------- actions

async function act(name, body, box) {
  for (const b of box.querySelectorAll("button")) b.disabled = true;
  showError("");
  try {
    render(await call(name, { run_id: state.runId }, body));  // running: follows the events
  } catch (err) {
    showError(err.message);
    refresh();
  }
}

$("start-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const body = { request: $("request").value };
  const dollars = $("start-dollars").value;
  if (dollars) body.max_dollars = Number(dollars);
  const button = ev.target.querySelector("button");
  button.disabled = true;
  try {
    const view = await call("startRun", {}, body);
    location.hash = view.run_id;  // opens it (hashchange)
    loadRuns();
  } catch (err) {
    alert(err.message);
  } finally {
    button.disabled = false;
  }
});

function fromHash() {
  const runId = location.hash.slice(1);
  if (/^run-[0-9a-f]{16}$/.test(runId) && runId !== state.runId) openRun(runId);
}

window.addEventListener("hashchange", fromHash);
loadRuns();
fromHash();
