// Showrunner replay page: plays back a RECORDED real run (serve/recordings.py). Plain
// JavaScript, no build step, no external files. Nothing on this page is live: it only
// reads the routes in ROUTES (a test checks that each exists on the server), and every
// screen says that it shows a recording.
"use strict";

const ROUTES = {
  listRecordings: ["GET", "/recordings"],
  getRecording: ["GET", "/recordings/{rec_id}"],
  events: ["GET", "/recordings/{rec_id}/events"],
  keyframe: ["GET", "/recordings/{rec_id}/keyframes/{shot_id}"],
  video: ["GET", "/recordings/{rec_id}/video"],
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

const STAGE_ORDER = ["interview", "plot", "script", "storyboard", "keyframes", "audio", "clips",
  "assemble"];

const state = {
  rec: null,
  source: null,
  lastEventId: 0,
  stage: null,
  questions: 0,
  shown: new Set(),
};

const $ = (id) => document.getElementById(id);

function url(name, params = {}, query = null) {
  let path = ROUTES[name][1].replace(/\{(\w+)\}/g, (_, key) => encodeURIComponent(params[key]));
  if (query) path += "?" + new URLSearchParams(query).toString();
  return path;
}

async function call(name, params = {}) {
  const response = await fetch(url(name, params), { headers: { Accept: "application/json" } });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error((data && data.detail) || `HTTP ${response.status}`);
  return data;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function clock(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function money(value) {
  return "$" + Number(value).toFixed(4).replace(/\.?0+$/, "");
}

function offset(at) {
  return (Date.parse(at) - Date.parse(state.rec.recorded_at)) / 1000;
}

// --------------------------------------------------------------------------- loading

async function start() {
  try {
    const { recordings } = await call("listRecordings");
    if (!recordings.length) {
      showLoadError("This server has no recordings.");
      return;
    }
    const picker = $("picker");
    picker.replaceChildren(...recordings.map((r) =>
      el("option", { value: r.id }, `${r.title || r.id} (recorded ${r.recorded_at.slice(0, 10)})`)));
    picker.hidden = recordings.length < 2;
    picker.onchange = () => open(picker.value);
    const wanted = location.hash.slice(1);
    await open(recordings.some((r) => r.id === wanted) ? wanted : recordings[0].id);
  } catch (err) {
    showLoadError(err.message);
  }
}

function showLoadError(text) {
  $("load-error").textContent = text;
  $("load-error").hidden = false;
}

async function open(id) {
  stop();
  const rec = await call("getRecording", { rec_id: id });
  if (rec.recording !== true || rec.live !== false) {
    showLoadError("The server did not mark this as a recording; not showing it.");
    return;
  }
  state.rec = rec;
  $("picker").value = id;
  $("title").textContent = rec.title || "Recorded run";
  $("rec-id").textContent = rec.id;
  $("request").textContent = rec.request;
  $("notes").replaceChildren(...(rec.notes || []).map((n) => el("li", {}, n)));
  const date = new Date(rec.recorded_at);
  const facts = [
    ["Recorded", `${date.toUTCString()} (a real run; this is its replay)`],
    ["Models", [...rec.models.llm, ...rec.models.media].join("; ")],
    ["Real duration", `${clock(rec.duration_s)} (${rec.events} events)`],
    ["Replay", `about ${clock(rec.replay.replay_s)}: recorded gaps at ${rec.replay.speed}x ` +
      `speed, none longer than ${rec.replay.max_gap_s} s`],
    ["Cost", `${money(rec.cost.totals.cost.total)} over ${rec.cost.totals.calls} ledger ` +
      `entries (${rec.cost.totals.cost_complete ? "all priced" : "INCOMPLETE"})`],
  ];
  $("facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  reset();
  play();
}

// --------------------------------------------------------------------------- replay

function reset() {
  Object.assign(state, { lastEventId: 0, stage: null, questions: 0, shown: new Set() });
  for (const box of ["interview-box", "script-box", "storyboard-box", "keyframes-box",
    "video-box"]) $(box).hidden = true;
  for (const list of ["interview", "script", "shots", "keyframes", "events", "characters"]) {
    $(list).replaceChildren();
  }
  $("video").removeAttribute("src");
  renderStages();
  progress();
}

function stop() {
  if (state.source) state.source.close();
  state.source = null;
}

function play() {
  stop();
  const rec = state.rec;
  const source = new EventSource(url("events", { rec_id: rec.id }, { after: state.lastEventId }));
  state.source = source;
  $("stream-state").textContent = "(replaying the recording)";
  for (const type of EVENT_TYPES) {
    source.addEventListener(type, (message) => {
      if (state.rec !== rec) return;
      state.lastEventId = Number(message.lastEventId) || state.lastEventId;
      onEvent(type, JSON.parse(message.data));
    });
  }
  source.addEventListener("end", (message) => {
    source.close();
    if (state.source === source) state.source = null;
    if (state.rec !== rec) return;
    const end = JSON.parse(message.data);
    state.lastEventId = end.last_event_id;
    $("stream-state").textContent = "(end of the recording)";
    finish();
  });
  source.onerror = () => {
    if (source.readyState !== EventSource.CLOSED) $("stream-state").textContent = "(reconnecting)";
  };
}

function onEvent(type, e) {
  if (type === "model_delta") return;
  const stage = e.stage || state.stage;
  if (stage && stage !== state.stage) enterStage(stage);
  if (type === "run_finished" && e.agent === "interview-question") showQuestion(state.questions);
  if (type === "run_finished" && e.agent === "plot-outline") showPlot();
  if (type === "artifact_accepted" && e.subject) showShot(e.subject);
  const [text, cls] = describe(type, e);
  const list = $("events");
  const stick = list.scrollTop + list.clientHeight >= list.scrollHeight - 4;
  list.append(el("li", { class: cls || null, value: state.lastEventId },
    el("span", { class: "t" }, "+" + clock(offset(e.at))), text));
  if (stick) list.scrollTop = list.scrollHeight;
  progress(e);
}

function enterStage(stage) {
  const before = STAGE_ORDER.indexOf(stage);
  if (before > STAGE_ORDER.indexOf("script")) showScript();  // the script was approved
  if (before > STAGE_ORDER.indexOf("storyboard")) showStoryboard();
  state.stage = stage;
  renderStages();
}

function progress(e = null) {
  const rec = state.rec;
  if (!rec) return;
  const at = e ? clock(offset(e.at)) : "00:00";
  $("progress").textContent = `event ${state.lastEventId} of ${rec.events}; ` +
    `at ${at} of ${clock(rec.duration_s)} in the real run`;
}

function renderStages() {
  const rec = state.rec;
  const current = STAGE_ORDER.indexOf(state.stage);
  $("stages").replaceChildren(...rec.stages.map((s) => {
    const i = STAGE_ORDER.indexOf(s.stage);
    const cls = state.stage === "done" || (current >= 0 && i < current) ? "done"
      : (i === current ? "current" : "");
    return el("li", { class: cls || null }, `${s.stage} ${s.duration_s} s`);
  }));
}

function finish() {
  showQuestion(Infinity);
  showPlot();
  showScript();
  showStoryboard();
  for (const shot of state.rec.keyframes.shots) showShot(shot.id);
  showVideo();
  state.stage = "done";
  renderStages();
  progress();
  $("progress").textContent = `end of the recording: ${state.rec.events} events replayed; ` +
    `the real run took ${clock(state.rec.duration_s)}`;
}

// --------------------------------------------------------------------------- sections

function showQuestion(upTo) {
  const questions = state.rec.interview.questions;
  const target = Math.min(upTo === Infinity ? questions.length : upTo + 1, questions.length);
  const list = $("interview");
  while (state.questions < target) {
    const q = questions[state.questions];
    list.append(el("li", {}, el("div", {}, q.question),
      el("div", { class: "answer" }, "Answer: " + q.answer)));
    state.questions += 1;
  }
  if (state.questions) $("interview-box").hidden = false;
}

function once(key) {
  if (state.shown.has(key)) return false;
  state.shown.add(key);
  return true;
}

function showPlot() {
  if (!once("plot")) return;
  const plot = state.rec.plot;
  $("logline").replaceChildren(el("b", {}, plot.title + ": "), plot.logline);
  $("script-box").hidden = false;
}

function showScript() {
  showPlot();
  if (!once("script")) return;
  const script = state.rec.script;
  const sources = [...new Set(script.sources)];
  $("script").replaceChildren(...[
    el("div", { class: "muted" }, `Script version ${script.version}, ${script.outcome}` +
      (script.reviews.length ? ` (review: ${script.reviews.map((r) => r.decision).join(", ")})` : "")),
    ...script.scenes.map((scene, i) => el("div", { class: "scene" },
      el("b", {}, `Scene ${i + 1} (${scene.duration_s} s)`),
      el("div", {}, "Visuals: " + scene.visuals),
      el("div", {}, "Narration: " + (scene.narration || "(none)")))),
    sources.length ? el("div", { class: "muted" }, "Retrieved sources: " + sources.join("; "))
      : el("span"),
  ]);
}

function showStoryboard() {
  if (!once("storyboard")) return;
  const board = state.rec.storyboard;
  $("style").textContent = `Version ${board.version}, ${board.outcome}. Style: ${board.style}`;
  $("characters").replaceChildren(...board.characters.map((c) =>
    el("li", {}, el("b", {}, c.name), ` (${c.role}): ${c.look}`)));
  $("shots").replaceChildren(...board.shots.map((shot) => el("div", { class: "shot" },
    el("b", {}, `${shot.id} (${shot.duration_s} s) `), shot.framing,
    el("div", {}, shot.action),
    el("div", { class: "muted" }, "Image prompt: " + shot.image_prompt))));
  $("storyboard-box").hidden = false;
}

function fixed(value, digits) {
  return value === null || value === undefined ? "-" : Number(value).toFixed(digits);
}

function showShot(id) {
  if (!once("shot:" + id)) return;
  const kf = state.rec.keyframes;
  const shot = kf.shots.find((s) => s.id === id);
  if (!shot) return;
  const gate = kf.gate;
  $("gate").textContent = `Pass ${kf.pass}: ${kf.generated} images generated at ` +
    `${kf.width}x${kf.height}. Gate: alignment at least ${gate.min_alignment}, character ` +
    `ratio at least ${gate.min_character_ratio}, style ratio at least ${gate.min_style_ratio}` +
    (gate.calibrated ? "" : " (uncalibrated floors)") + ".";
  const frame = el("div", { class: "frame" },
    shot.image_url ? el("img", { src: url("keyframe", { rec_id: state.rec.id, shot_id: shot.id }),
      alt: shot.prompt || shot.id, loading: "lazy" }) : null,
    el("div", {}, el("b", {}, shot.id), " ",
      el("span", { class: "badge " + shot.status }, shot.status.replace("_", " "))),
    el("div", { class: "muted" }, `attempt ${shot.attempt || "-"} of ${shot.attempts}; ` +
      `alignment ${fixed(shot.alignment, 3)}; aesthetic ${fixed(shot.aesthetic, 2)}`),
    el("ul", { class: "cands muted" }, shot.candidates.map((c) => el("li", {},
      `${c.accepted ? "accepted" : "candidate"}: ${c.passed ? "passed" : "failed"}, ` +
      `alignment ${fixed(c.alignment, 3)}, style ratio ${fixed(c.style_ratio, 2)}` +
      (c.failures.length ? `: ${c.failures.join("; ")}` : "")))));
  const grid = $("keyframes");
  const order = kf.shots.map((s) => s.id);
  const after = [...grid.children].find((n) => order.indexOf(n.dataset.shot) > order.indexOf(id));
  frame.dataset.shot = id;
  grid.insertBefore(frame, after || null);
  $("keyframes-box").hidden = false;
}

function showVideo() {
  if (!once("video")) return;
  const rec = state.rec;
  if (rec.video && rec.video.url) $("video").src = url("video", { rec_id: rec.id });
  $("video-facts").textContent = `${rec.video.duration_s} s, ${rec.video.width}x` +
    `${rec.video.height}; rendered by the run on ${rec.finished_at.slice(0, 10)}. ` +
    "This is the recording's file, not a new render.";
  const rows = rec.cost.rows.map((r) => el("tr", {},
    el("td", {}, r.stage || "-"), el("td", {}, `${r.provider}/${r.model}`),
    el("td", {}, r.purpose), el("td", { class: "num" }, r.calls),
    el("td", { class: "num" }, money(r.cost.total))));
  $("cost").replaceChildren(
    el("tr", {}, ["stage", "model", "purpose"].map((h) => el("th", {}, h)),
      el("th", { class: "num" }, "calls"), el("th", { class: "num" }, "cost")),
    ...rows);
  const t = rec.cost.totals;
  $("cost-note").textContent = `Total ${money(t.cost.total)} over ${t.calls} entries ` +
    `(${t.media_calls} media jobs), ${t.tokens.input + t.tokens.cache_read} input and ` +
    `${t.tokens.output} output tokens: every model ran locally, so nothing was billed.`;
  $("video-box").hidden = false;
}

// --------------------------------------------------------------------------- events

function describe(type, e) {
  const who = e.agent || e.stage;
  switch (type) {
    case "run_started": return [`${who}: started on ${e.provider}/${e.model}`];
    case "run_finished": return [`${who}: done (${e.stop.reason}, ${e.turns} turn(s))`];
    case "run_failed": return [`${who}: failed: ${e.error.type}`, "bad"];
    case "model_call_started": return [`${who}: model call, turn ${e.turn}`];
    case "model_call_finished": {
      const u = e.usage || {};
      const ms = e.latency_ms ? `, ${(e.latency_ms / 1000).toFixed(1)} s` : "";
      return [`${who}: model answered (${u.input_tokens || 0} in / ${u.output_tokens || 0} ` +
        `out${ms})`, e.error ? "bad" : ""];
    }
    case "approval_decided": return [`${who}: approval decided`];
    case "budget_tripped": return [`${who}: budget reached (${e.where})`, "bad"];
    case "media_job_started": return [`${who}: ${e.kind} job started on ${e.model}`];
    case "media_job_finished": return [`${who}: ${e.kind} made (${money(e.cost)})`];
    case "media_job_cache_hit": return [`${who}: ${e.kind} from the job table ($0)`];
    case "media_job_failed": return [`${who}: ${e.kind} job failed`, "bad"];
    case "score_recorded": {
      const s = e.scores || {};
      return [`${who}: scored ${e.artifact.slice(0, 8)} (alignment ${fixed(s.alignment, 3)}, ` +
        `aesthetic ${fixed(s.aesthetic, 2)})`];
    }
    case "artifact_accepted":
      return [`${who}: ${e.subject}: keyframe accepted, ` +
        (e.passed ? "passed the gate" : "best failing candidate") + ` (attempt ${e.attempt})`,
        e.passed ? "good" : "bad"];
    default: return [`${who}: ${type.replace(/_/g, " ")}`];
  }
}

$("play").addEventListener("click", () => { if (state.rec) { reset(); play(); } });
$("skip").addEventListener("click", () => {
  if (!state.rec) return;
  stop();
  $("stream-state").textContent = "(skipped to the end)";
  state.lastEventId = state.rec.events;
  finish();
});
start();
