// Keyframe labelling page: plain JavaScript, no build step, no external files.
// Talks to serve/labelling.py only through the routes in ROUTES (a test checks that each
// exists on the server). The page never sees scores or the gate's verdicts.
"use strict";

const ROUTES = {
  session: ["GET", "/labels/session"],
  item: ["GET", "/labels/items/{item_id}"],
  save: ["POST", "/labels/items/{item_id}"],
};

const state = {
  session: null,
  labelled: new Set(),
  pos: 0, // index in session.order
  item: null,
  answers: null,
  questions: [],
  active: 0,
  shownAt: 0,
  saving: false,
};

const $ = (id) => document.getElementById(id);

function url(name, params) {
  let path = ROUTES[name][1];
  for (const [k, v] of Object.entries(params || {})) path = path.replace(`{${k}}`, encodeURIComponent(v));
  return path;
}

async function call(name, params, body) {
  const method = ROUTES[name][0];
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(url(name, params), init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail ? JSON.stringify(data.detail) : `HTTP ${res.status}`);
  return data;
}

function showError(text) {
  const el = $("error");
  el.textContent = text || "";
  el.hidden = !text;
}

function questionsFor(item) {
  const qs = [{
    key: "alignment",
    text: "Does the image show what the prompt describes?",
    opts: [["yes", "yes"], ["partly", "partly"], ["no", "no"]],
  }];
  for (const ch of item.characters) {
    qs.push({
      key: "identity:" + ch.name,
      name: ch.name,
      text: `Is ${ch.name} the same character as in the reference images?`,
      opts: [["yes", "yes"], ["no", "no"], ["absent", "not in the frame"]],
    });
  }
  qs.push({
    key: "acceptable",
    text: "Is this acceptable as the keyframe for the shot?",
    opts: [["yes", "yes"], ["no", "no"]],
  });
  return qs;
}

function getAnswer(q) {
  if (q.name !== undefined) return state.answers.identity[q.name];
  return state.answers[q.key];
}

function setAnswer(q, value) {
  if (q.name !== undefined) state.answers.identity[q.name] = value;
  else state.answers[q.key] = value;
}

function complete() {
  return state.questions.every((q) => getAnswer(q) !== undefined);
}

function renderProgress() {
  const total = state.session.total;
  const done = state.labelled.size;
  $("progress").textContent = `${done} / ${total} labelled`;
  $("bar").style.width = `${(100 * done) / total}%`;
}

function renderQuestions() {
  const list = $("questions");
  list.replaceChildren();
  state.questions.forEach((q, qi) => {
    const li = document.createElement("li");
    if (qi === state.active) li.className = "active";
    const title = document.createElement("div");
    title.className = "q";
    title.textContent = q.text;
    li.appendChild(title);
    const opts = document.createElement("div");
    opts.className = "opts";
    q.opts.forEach(([value, text], oi) => {
      const b = document.createElement("button");
      b.type = "button";
      if (getAnswer(q) === value) b.className = "chosen";
      const k = document.createElement("kbd");
      k.textContent = String(oi + 1);
      b.append(k, text);
      b.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.active = qi;
        answer(oi);
      });
      opts.appendChild(b);
    });
    li.appendChild(opts);
    li.addEventListener("click", () => {
      state.active = qi;
      renderQuestions();
    });
    list.appendChild(li);
  });
}

function render() {
  const it = state.item;
  $("main").hidden = false;
  $("done").hidden = true;
  $("position").textContent = `item ${it.position} of ${it.total}`;
  const st = $("state");
  st.textContent = it.label ? "labelled before (Enter saves a change)" : "new";
  st.className = "badge " + (it.label ? "labelled" : "new");
  $("prompt").textContent = it.prompt;
  const img = $("image");
  img.src = it.image;
  const refs = $("refs");
  refs.replaceChildren();
  for (const ch of it.characters) {
    const box = document.createElement("div");
    box.className = "char";
    const name = document.createElement("b");
    name.textContent = `${ch.name}: reference images`;
    const thumbs = document.createElement("div");
    thumbs.className = "thumbs";
    for (const src of ch.references) {
      const r = document.createElement("img");
      r.src = src;
      r.alt = `${ch.name} reference`;
      thumbs.appendChild(r);
    }
    box.append(name, thumbs);
    refs.appendChild(box);
  }
  if (!it.characters.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No character is expected in this shot.";
    refs.appendChild(p);
  }
  renderQuestions();
  renderProgress();
}

async function open(pos) {
  const order = state.session.order;
  state.pos = (pos + order.length) % order.length;
  showError("");
  try {
    state.item = await call("item", { item_id: order[state.pos] });
  } catch (err) {
    showError(`Could not load the item: ${err.message}`);
    return;
  }
  const prev = state.item.label;
  state.answers = prev
    ? { alignment: prev.alignment, identity: { ...prev.identity }, acceptable: prev.acceptable }
    : { identity: {} };
  state.questions = questionsFor(state.item);
  state.active = 0;
  state.shownAt = performance.now();
  render();
  prefetch();
}

function nextUnlabelled(from) {
  const order = state.session.order;
  for (let k = 1; k <= order.length; k++) {
    const p = (from + k) % order.length;
    if (!state.labelled.has(order[p])) return p;
  }
  return -1;
}

async function prefetch() {
  const p = nextUnlabelled(state.pos);
  if (p < 0) return;
  try {
    const it = await call("item", { item_id: state.session.order[p] });
    new Image().src = it.image;
  } catch (err) {
    /* only a prefetch */
  }
}

function showDone() {
  $("main").hidden = true;
  $("done").hidden = false;
  renderProgress();
}

async function save() {
  if (state.saving || !complete()) return;
  state.saving = true;
  const body = {
    alignment: state.answers.alignment,
    identity: state.answers.identity,
    acceptable: state.answers.acceptable,
    seconds: Math.round((performance.now() - state.shownAt) / 100) / 10,
  };
  try {
    await call("save", { item_id: state.item.id }, body);
    state.labelled.add(state.item.id);
    const p = nextUnlabelled(state.pos);
    if (p < 0) showDone();
    else await open(p);
  } catch (err) {
    showError(`Not saved: ${err.message}`);
  } finally {
    state.saving = false;
  }
}

function answer(optionIndex) {
  const q = state.questions[state.active];
  if (!q || optionIndex >= q.opts.length) return;
  setAnswer(q, q.opts[optionIndex][0]);
  const last = state.active === state.questions.length - 1;
  if (last && complete()) {
    renderQuestions();
    save();
    return;
  }
  if (!last) state.active += 1;
  renderQuestions();
}

document.addEventListener("keydown", (ev) => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey || !state.item) return;
  if (!$("done").hidden && ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
  if (["1", "2", "3"].includes(ev.key)) {
    answer(Number(ev.key) - 1);
  } else if (ev.key === "Backspace") {
    state.active = Math.max(0, state.active - 1);
    renderQuestions();
  } else if (ev.key === "Enter") {
    save();
  } else if (ev.key === "ArrowLeft") {
    open(state.item.id === null ? -1 : state.pos - 1); // from the start's done screen: last
  } else if (ev.key === "ArrowRight" || ev.key === "s" || ev.key === "S") {
    open(state.item.id === null ? 0 : state.pos + 1); // from the start's done screen: first
  } else {
    return;
  }
  ev.preventDefault();
});

$("prev").addEventListener("click", () => open(state.pos - 1));
$("skip").addEventListener("click", () => open(state.pos + 1));

async function start() {
  try {
    state.session = await call("session");
  } catch (err) {
    showError(`Could not start: ${err.message}`);
    return;
  }
  const s = state.session;
  state.labelled = new Set(s.labelled);
  $("who").textContent = `labelling as ${s.labeller} into ${s.labels_file}`;
  $("test-banner").hidden = !s.test;
  if (s.images_missing) {
    showError(`${s.images_missing} image(s) of the label set are missing on disk: run python -m evals.labelset check`);
  }
  const p = nextUnlabelled(-1);
  if (p < 0) {
    state.item = { id: null };
    showDone();
  } else {
    await open(p);
  }
}

start();
