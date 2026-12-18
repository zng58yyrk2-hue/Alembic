// Local workbench. Talks to the harness only through /api; every
// piece of model or file text is inserted with textContent (Markdown goes through md.js, which builds nodes the
// same way). Icons are inline SVG built with createElementNS from the fixed table below - never from model text.
"use strict";

const tabStore = {  // per-tab session state so reloading keeps the auth token and open chat
  get(key) { try { return sessionStorage.getItem("q4." + key); } catch (e) { return null; } },
  set(key, value) { try { if (value) sessionStorage.setItem("q4." + key, value); else sessionStorage.removeItem("q4." + key); } catch (e) { /* private window */ } },
};
const hashToken = new URLSearchParams(location.hash.slice(1)).get("token") || "";
const token = hashToken || tabStore.get("token") || "";
if (hashToken) tabStore.set("token", hashToken);
if (location.hash) history.replaceState(null, "", location.pathname);  // keep the token out of the visible address bar

// ------------------------------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
};
const store = {  // per-viewer conveniences only; the page works the same when storage is blocked
  get(key) { try { return localStorage.getItem("q4." + key); } catch (e) { return null; } },
  set(key, value) { try { localStorage.setItem("q4." + key, value); } catch (e) { /* private window */ } },
};
async function api(path, body, options = {}) {
  const opts = { ...options, headers: { Authorization: "Bearer " + token } };
  if (body !== undefined) {
    opts.method = "POST";
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) {
    const error = new Error(friendlyError((data && data.error) || res.status + ""));
    error.status = res.status;
    throw error;
  }
  return data;
}
const fmtK = (n) => (n === null || n === undefined) ? "—" : n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "K" : String(n);
function fmtDur(s) {
  s = Math.max(0, Math.round(s || 0));
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m " + (s % 60) + "s";
  return Math.floor(s / 3600) + "h " + Math.floor((s % 3600) / 60) + "m";
}
const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");
function friendlyError(msg) {
  const m = String(msg || "");
  const table = [
    [/model is not loaded/, "The model isn't loaded"],
    [/memory guard stopped the model/, "The memory guard stopped the model. Load it again once memory frees up."],
    [/failed to load/, "The model failed to load"],
    [/still working; stop it or wait/, "This chat is still working. Stop it or wait for it to finish."],
    [/mode is fixed once the conversation has started/, "The mode is fixed once a chat starts. Start a new chat to switch."],
    [/stop the session before deleting it/, "Stop the chat before deleting it"],
    [/session\(s\) still working/, "Some chats are still running"],
    [/not working right now/, "This chat isn't running right now"],
    [/effort must be one of/, "This model doesn't support that effort level"],
    [/message longer than/, "This message is too long for a single turn. Try splitting it or saving it as a file."],
    [/exceeds the (?:entire )?scheduler context budget/, "This conversation is too long to fit in the model context window. Start a new chat or shorten your message."],
    [/only \.html, \.htm and \.svg/, "Only .html, .htm and .svg files can be previewed"],
    [/preview link expired/, "The preview link expired. Open it again from the file list."],
  ];
  for (const [re, text] of table) if (re.test(m)) return text;
  return m;
}

// ------------------------------------------------------------------------------------------ icons
const SVG_NS = "http://www.w3.org/2000/svg";
const ICONS = {
  plus: ["M12 5v14", "M5 12h14"],
  search: ["M11 4a7 7 0 1 0 0 14a7 7 0 1 0 0-14z", "M20 20l-4-4"],
  trash: ["M4 7h16", "M10 11v6", "M14 11v6", "M6 7l1 13h10l1-13", "M9 7V4h6v3"],
  panel: ["M4 5h16v14H4z", "M15 5v14"],
  chevron: ["M6 9l6 6 6-6"],
  close: ["M6 6l12 12", "M18 6L6 18"],
  "arrow-up": ["M12 19V5", "M6 11l6-6 6 6"],
  pencil: ["M4 20l4-1 11-11-3-3L5 16z", "M14 6l3 3"],
  copy: ["M9 9h10v10H9z", "M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"],
  check: ["M5 13l4 4L19 7"],
  file: ["M6 3h8l4 4v14H6z", "M14 3v4h4"],
  folder: ["M3 6h6l2 2h10v11H3z"],
  play: ["M7 5l12 7-12 7z"],
  flask: ["M9 3h6", "M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3", "M7.5 15h9"],
  globe: ["M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18z", "M3 12h18", "M12 3c3 3 3 15 0 18", "M12 3c-3 3-3 15 0 18"],
  eye: ["M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z", "M12 9a3 3 0 1 0 0 6a3 3 0 1 0 0-6z"],
  users: ["M9 11a4 4 0 1 0 0-8a4 4 0 1 0 0 8z", "M2 21c0-4 3-6 7-6s7 2 7 6", "M16 3.5a4 4 0 0 1 0 7", "M22 21c0-3-1.5-5-4-5.6"],
  undo: ["M9 14L4 9l5-5", "M4 9h11a5 5 0 0 1 0 10h-3"],
  send: ["M4 12l16-8-6 16-3-7z", "M11 13l9-9"],
  book: ["M4 19V5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"],
  list: ["M10 6h10", "M10 12h10", "M10 18h10", "M4 6h.01", "M4 12h.01", "M4 18h.01"],
  code: ["M8 8l-4 4 4 4", "M16 8l4 4-4 4"],
  text: ["M6 3h12v18H6z", "M9 8h6", "M9 12h6", "M9 16h4"],
  merge: ["M6 4v6a4 4 0 0 0 4 4h8", "M15 11l3 3-3 3"],
  bolt: ["M13.5 2.2L4.4 13.4h6.7l-1.4 8.4 9.9-11.4h-6.7z"],
  reset: ["M5.4 8.2A7.6 7.6 0 1 1 4.5 13.1", "M5.1 4.5v3.8h3.8"],
  lock: ["M6 11h12v10H6z", "M8 11V7a4 4 0 0 1 8 0v4"],
  image: ["M4 5h16v14H4z", "M9 9.5a1.5 1.5 0 1 0 0 3a1.5 1.5 0 1 0 0-3z", "M20 15l-4.5-4.5L9 17l-2.5-2.5L4 17"],
  snow: ["M12 3v18", "M4.2 7.5l15.6 9", "M19.8 7.5l-15.6 9", "M9.5 4.5L12 7l2.5-2.5", "M9.5 19.5L12 17l2.5 2.5"],
  dot: ["M12 11.5a.5.5 0 1 0 0 1a.5.5 0 1 0 0-1z"],
};
const FILLED = { sparkle: "M12 2l2.3 7.7L22 12l-7.7 2.3L12 22l-2.3-7.7L2 12l7.7-2.3z", stop: "M7 7h10v10H7z" };
function icon(name, cls) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "ic" + (cls ? " " + cls : ""));
  svg.setAttribute("aria-hidden", "true");
  if (FILLED[name]) {
    svg.setAttribute("fill", "currentColor");
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", FILLED[name]);
    svg.append(p);
    return svg;
  }
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  for (const d of ICONS[name] || ICONS.dot) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}
function hydrateIcons(root) {
  (root || document).querySelectorAll(".ic-slot[data-icon]").forEach((slot) => {
    if (!slot.firstElementChild) slot.append(icon(slot.dataset.icon));
  });
}

// ------------------------------------------------------------------------------------------ words
const STATUS_TEXT = { idle: "Idle", running: "Running", paused: "Paused", stopped: "Stopped", done: "Done", failed: "Failed", incomplete: "Unfinished · say 继续 to go on" };
const MODE_TEXT = { quick: "Chat", solo: "Work", ultra: "Ultra" };
const MODE_HINT = {
  quick: "Chat: one question, one answer. No tools, fastest.",
  solo: "Work: writes files, runs code, reads the errors and fixes them.",
  ultra: "Ultra: the main agent decides when to split the job across up to 4 parallel agents.",
};
const LEAD = { main: "Main agent", solo: "Assistant", quick: "Assistant" };
const PLACEHOLDER = {
  quick: "Ask anything…",
  solo: "Describe a task…",
  ultra: "Describe a bigger task. Ultra decides whether to split it…",
};
// The four Ultra agents. The harness names each job after its module ("timer", "page"); the page gives whoever
// takes a job a fixed seat, so the same name and colour follow that agent through cards, steps and files.
const SEATS = ["Nova", "Echo", "Atlas", "Iris"];
const EFFORTS = [  // [value, label, what it means]
  ["off", "Off", "No thinking, straight to the answer. Fastest; good for small talk and simple questions."],
  ["low", "Low", "A quick think. Good for renames and small fixes."],
  ["high", "High", "Enough for everyday work, including tasks that need checking."],
  ["xhigh", "Extra High", "Thinks deeply and takes longer. For hard problems and multi-step builds."],
  ["max", "Max", "3 parallel attempts, sandbox verification, and synthesis."],
];
const EFFORT_TEXT = Object.fromEntries(EFFORTS.map(([v, l]) => [v, l]));
const DEFAULT_EFFORT = { quick: "high", solo: "high", ultra: "high" };
const TOOL = {
  write_file: ["pencil", "Write"], read_file: ["file", "Read"], edit_file: ["pencil", "Edit"], list_files: ["folder", "List"],
  search_files: ["search", "Search"], run_python: ["play", "Run"], run_tests: ["flask", "Test"], check_web: ["globe", "Check page"],
  check_visual: ["eye", "Check screenshot"], spawn_subagents: ["users", "Dispatch"], send_back: ["undo", "Send back"],
  submit_report: ["send", "Submit"], load_playbook: ["book", "Playbook"], update_todo: ["list", "Update plan"],
  assemble_files: ["merge", "Assemble"], web_search: ["search", "Search web"], fetch_url: ["globe", "Read page"],
};
const PLAYBOOK_TEXT = { solo: "Solo", split_modules: "Split by module", parallel_variants: "Parallel variants",
                        builder_reviewer: "Builder + reviewer", web_scenes: "Web scenes", long_report: "Long report",
                        parallel_attempts: "Parallel attempts", maker_checker: "Maker + checker", report: "Long report" };
const SUGGESTIONS = [
  ["quick", "Explain prefix caching in plain words"],
  ["solo", "Write a Fibonacci function and prove it with unit tests"],
  ["ultra", "Build a Pomodoro web page with unit-tested timer logic"],
];

// ------------------------------------------------------------------------------------------ state
const state = {
  sessions: [], current: null, meta: null, composerMode: "ultra", requireTeam: false, webSearch: true, status: null, live: false,
  streamAbort: null, lastSignature: "", menuOpen: false, inspectorTab: "files", speeds: [],
  sessionEfforts: {}, pendingImages: [],
};
let view = null;  // per-session render state, rebuilt on every switch

function freshView(sid) {
  return {
    sid, pending: [], members: new Map(), memberEvents: new Map(), agentToMember: new Map(), seats: new Map(),
    currentWave: null, hasUser: false, lastSeq: 0, catchUpBusy: false, lastEffort: null, lastPromptTokens: 0, effortUserPicked: false,
    ledger: null, todo: [], lastLeadTurn: null, runStartedAt: null, waiting: new Map(), files: new Map(), thinkGroup: null,
    liveOpen: new Set(), liveRows: new Map(), livePending: false, filesBusy: false, fileRequest: 0, memberDetail: null,
    selectedFile: null, previewPath: null, previewUrl: null, memberShown: null, followTail: true, planAuto: null,
    attachmentCache: new Map(),
  };
}

// ------------------------------------------------------------------------------------------ agents
function seatOf(name) { return view && view.seats.has(name) ? view.seats.get(name) : 0; }
function persona(name) { return SEATS[seatOf(name) % SEATS.length]; }
function personaLabel(name) { return persona(name) + " (" + name + ")"; }
function seatWave(names) {
  // Keep the seat of anyone already seated; newcomers take the lowest seat no one else in this wave holds.
  const taken = new Set(names.filter((n) => view.seats.has(n)).map((n) => view.seats.get(n)));
  for (const n of names) {
    if (view.seats.has(n)) continue;
    let s = 0;
    while (taken.has(s) && s < SEATS.length - 1) s += 1;
    taken.add(s);
    view.seats.set(n, s);
  }
}
function personaTag(name) {
  const t = el("span", "persona seat-" + seatOf(name));
  t.append(el("i", "pdot"), el("b", "", persona(name)));
  return t;
}

// ------------------------------------------------------------------------------------------ toasts / dialog
function toast(text, opts = {}) {
  const box = el("div", "toast" + (opts.error ? " err" : ""));
  box.append(el("span", "", text));
  if (opts.action) {
    const b = el("button", "", opts.action[0]);
    b.type = "button";
    b.addEventListener("click", () => { box.remove(); opts.action[1](); });
    box.append(b);
  }
  $("toasts").append(box);
  setTimeout(() => box.remove(), opts.ms || (opts.action ? 7000 : 3800));
}
function confirmDialog(title, text, okText = "OK") {
  return new Promise((resolve) => {
    const alt = $("dialog-alt");
    if (alt) { alt.classList.add("hidden"); alt.onclick = null; }
    $("dialog-title").textContent = title;
    $("dialog-text").textContent = text;
    $("dialog-ok").textContent = okText;
    $("dialog").classList.remove("hidden");
    const done = (v) => { $("dialog").classList.add("hidden"); $("dialog-ok").onclick = null; $("dialog-cancel").onclick = null; resolve(v); };
    $("dialog-ok").onclick = () => done(true);
    $("dialog-cancel").onclick = () => done(false);
  });
}
function confirmChoiceDialog(title, text, okText, altText) {
  return new Promise((resolve) => {
    const alt = $("dialog-alt");
    $("dialog-title").textContent = title;
    $("dialog-text").textContent = text;
    $("dialog-ok").textContent = okText;
    if (alt) {
      alt.textContent = altText;
      alt.classList.remove("hidden");
    }
    $("dialog").classList.remove("hidden");
    const done = (v) => {
      $("dialog").classList.add("hidden");
      $("dialog-ok").onclick = null;
      $("dialog-cancel").onclick = null;
      if (alt) { alt.onclick = null; alt.classList.add("hidden"); }
      resolve(v);
    };
    $("dialog-ok").onclick = () => done("ok");
    if (alt) alt.onclick = () => done("alt");
    $("dialog-cancel").onclick = () => done("cancel");
  });
}

// ------------------------------------------------------------------------------------------ sidebar
async function refreshSessions(force) {
  const activeView = view;
  let rows;
  try { rows = await api("/api/sessions"); } catch (e) { setConn(false); return; }
  setConn(true);
  state.sessions = rows;
  const cur = rows.find((r) => r.id === state.current);
  if (cur && view === activeView && state.meta) {
    const wasLive = state.live;
    state.live = !!cur.live;
    state.meta = cur;
    renderHeader();
    if (wasLive && !state.live) { hideLive(); refreshFiles(); }
    if (!wasLive && state.live) pollLive();
  }
  const q = $("search").value.trim().toLowerCase();
  const signature = JSON.stringify([state.current, q, rows.map((r) => [r.id, r.title, r.mode, r.status, r.live])]);
  if (!force && (signature === state.lastSignature || state.menuOpen)) return;
  state.lastSignature = signature;
  const list = $("sessions");
  list.replaceChildren();
  const startOfDay = new Date(); startOfDay.setHours(0, 0, 0, 0);
  const groups = [["In progress", []], ["Today", []], ["Earlier", []]];
  for (const r of rows) {
    if (q && !String(r.title || "").toLowerCase().includes(q)) continue;
    const active = r.live || r.status === "running" || r.status === "paused";
    const today = (r.updated || r.created || 0) * 1000 >= startOfDay.getTime();
    groups[active ? 0 : today ? 1 : 2][1].push(r);
  }
  for (const [label, items] of groups) {
    if (!items.length) continue;
    list.append(el("div", "group-label", label));
    for (const r of items) list.append(sessionRow(r));
  }
  if (!list.childNodes.length) list.append(el("p", "empty", q ? "No matching chats" : "No chats yet"));
}

function sessionRow(r) {
  const row = el("div", "srow" + (r.id === state.current ? " active" : ""));
  row.setAttribute("role", "button");
  row.tabIndex = 0;
  const st = el("span", "st " + (r.live ? "running" : r.status));
  st.title = STATUS_TEXT[r.live ? "running" : r.status] || r.status;
  row.append(st, el("span", "t", r.title || "New chat"));
  if (r.mode === "ultra") row.append(el("span", "m m-ultra", "Ultra"));
  row.title = (r.title || "New chat") + " · " + (MODE_TEXT[r.mode] || r.mode) + " · " + (STATUS_TEXT[r.live ? "running" : r.status] || r.status);
  const more = el("button", "more");
  more.type = "button";
  more.title = "More";
  more.setAttribute("aria-label", "More actions");
  more.append(el("span", "", "⋯"));
  more.addEventListener("click", (e) => { e.stopPropagation(); sessionMenu(r, more); });
  row.append(more);
  row.addEventListener("click", () => openSession(r.id));
  row.addEventListener("keydown", (e) => { if (e.key === "Enter") openSession(r.id); });
  return row;
}

function closeMenus() {
  document.querySelectorAll(".menu").forEach((m) => {
    if (typeof m._cleanup === "function") m._cleanup();
    m.remove();
  });
  state.menuOpen = false;
  $("btn-effort").setAttribute("aria-expanded", "false");
}
function sessionMenu(r, anchor) {
  closeMenus();
  const menu = el("div", "menu");
  const add = (label, fn, cls) => { const b = el("button", cls || "", label); b.type = "button"; b.addEventListener("click", () => { closeMenus(); fn(); }); menu.append(b); };
  add("Rename", () => { if (state.current !== r.id) openSession(r.id).then(startRename); else startRename(); });
  add("Move to trash", () => deleteSession(r), "danger");
  const rect = anchor.getBoundingClientRect();
  menu.style.left = rect.left + "px";
  menu.style.top = rect.bottom + 4 + "px";
  document.body.append(menu);
  state.menuOpen = true;
}
document.addEventListener("click", (e) => {
  if (!e.target.closest("#slash-menu, #input")) closeSlashMenu();
  if (e.target.closest(".menu") || e.target.closest(".more") || e.target.closest("#btn-effort") || e.target.id === "model-idle" || e.target.id === "model-profile") return;
  closeMenus();
});

async function deleteSession(r) {
  if (r.live) { toast("Stop the chat before deleting it", { error: true }); return; }
  try {
    const res = await api("/api/sessions/" + r.id + "/delete", {});
    if (state.current === r.id) newSession();
    refreshSessions(true);
    toast("Moved to trash: " + (r.title || "chat"), { action: ["Undo", async () => {
      try { await api("/api/trash/restore", { entry: res.trash_entry }); refreshSessions(true); toast("Restored"); } catch (e) { toast(e.message, { error: true }); }
    }] });
  } catch (e) { toast(e.message, { error: true }); }
}

async function showTrash() {
  let entries = [];
  try { entries = await api("/api/trash"); } catch (e) { toast(e.message, { error: true }); return; }
  closeMenus();
  const menu = el("div", "menu");
  if (!entries.length) menu.append(el("p", "empty", "Trash is empty"));
  for (const entry of entries.slice().reverse().slice(0, 30)) {
    const [sid, ts] = entry.split("--");
    const when = new Date(parseInt(ts, 10) * 1000).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    const b = el("button", "", "Restore " + sid.slice(0, 15) + "… (deleted " + when + ")");
    b.type = "button";
    b.addEventListener("click", async () => {
      closeMenus();
      try { await api("/api/trash/restore", { entry }); refreshSessions(true); toast("Restored"); } catch (e) { toast(e.message, { error: true }); }
    });
    menu.append(b);
  }
  const rect = $("trash-link").getBoundingClientRect();
  menu.style.left = rect.left + "px";
  menu.style.bottom = (window.innerHeight - rect.top + 4) + "px";
  document.body.append(menu);
  state.menuOpen = true;
}

// ------------------------------------------------------------------------------------------ header / composer
function currentMode() { return state.meta ? state.meta.mode : state.composerMode; }

function renderHeader() {
  const meta = state.meta;
  const title = $("session-title");
  const modeChip = $("session-mode");
  const statusChip = $("session-status");
  if (!meta) {
    title.textContent = "New chat";
    modeChip.classList.add("hidden");
    statusChip.classList.add("hidden");
  } else {
    title.textContent = meta.title || "New chat";
    modeChip.textContent = MODE_TEXT[meta.mode] || meta.mode;
    modeChip.className = "chip mode-" + meta.mode;
    const st = state.live ? (meta.status === "paused" ? "paused" : "running") : meta.status;
    statusChip.textContent = STATUS_TEXT[st] || st;
    statusChip.className = "chip " + st;
  }
  const live = state.live;
  const paused = meta && meta.status === "paused";
  $("btn-stop").classList.toggle("hidden", !live);
  $("btn-pause").classList.toggle("hidden", !live || paused);
  $("btn-resume").classList.toggle("hidden", !live || !paused);
  renderComposer();
}

function renderComposer() {
  const locked = !!(state.meta && view && view.hasUser);
  const mode = currentMode();
  const kind = mode === "quick" ? "quick" : "work";
  document.querySelectorAll("#modes button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === kind)));
  $("modes").classList.toggle("locked", locked);
  $("modes").title = MODE_HINT[mode];
  const team = $("btn-team");
  team.classList.toggle("hidden", mode === "quick" || (locked && mode !== "ultra"));
  team.classList.toggle("active", mode === "ultra");
  team.classList.toggle("locked", locked);
  team.setAttribute("aria-pressed", String(mode === "ultra"));
  syncUltra();
  const teamBtn = $("btn-require-team");
  const showTeam = mode === "ultra";
  teamBtn.classList.toggle("hidden", !showTeam);
  teamBtn.setAttribute("aria-pressed", String(showTeam && state.requireTeam));
  teamBtn.classList.toggle("active", showTeam && state.requireTeam);
  const webBtn = $("btn-web");
  if (webBtn) {
    const prov = state.status && state.status.web_search ? state.status.web_search.provider : "keyless";
    webBtn.setAttribute("aria-pressed", String(state.webSearch));
    webBtn.classList.toggle("active", state.webSearch);
    webBtn.title = state.webSearch
      ? "Auto web search is ON (" + prov + "): the model searches when needed. Click to work offline."
      : "Offline mode: web search is off. Click to allow automatic web search.";
  }
  const attachBtn = $("btn-attach");
  if (attachBtn) {
    attachBtn.disabled = state.live;
    attachBtn.classList.toggle("active", state.pendingImages.length > 0);
  }
  const brandSub = $("brand-sub");
  if (brandSub) brandSub.textContent = state.webSearch ? "Local · auto web" : "Local · offline";
  $("mode-hint").textContent = locked ? "Mode fixed for this chat" : "";
  $("input").placeholder = PLACEHOLDER[mode];
  renderEffortButton();
  const send = $("send");
  const slash = readSlash($("input").value);
  const stop = state.live && !slash && !slashMenuOpen();
  send.replaceChildren(icon(stop ? "stop" : "arrow-up"));
  if (stop) {
    send.classList.add("stop");
    send.setAttribute("aria-label", "Stop");
    send.title = "Stop (Esc)";
    send.disabled = false;
  } else {
    send.classList.remove("stop");
    send.setAttribute("aria-label", slash?.name === "btw" && slash.argument ? "Send side question" : "Send");
    send.title = "Send (Enter)";
    send.disabled = !$("input").value.trim() && !state.pendingImages.length;
  }
}

async function setMode(mode) {
  if (state.meta && view && view.hasUser) return;
  if (state.meta) {
    try { state.meta = await api("/api/sessions/" + state.meta.id + "/mode", { mode }); } catch (e) { toast(e.message, { error: true }); return; }
  }
  state.composerMode = mode;
  renderHeader();
}
function pickKind(kind) {  // the Chat / Work switch; Work keeps the Ultra switch where it was
  const mode = currentMode();
  if (kind === "quick") setMode("quick");
  else if (mode === "quick") setMode(store.get("team") === "off" ? "solo" : "ultra");
}
async function toggleTeam() {
  const mode = currentMode();
  if (mode === "quick" || (state.meta && view && view.hasUser)) return;
  const next = mode === "ultra" ? "solo" : "ultra";
  store.set("team", next === "ultra" ? "on" : "off");
  await setMode(next);
  if (next === "ultra" && currentMode() === "ultra") ultraFx.ignite();
}
// ------------------------------------------------------------------------------------------ Ultra effects
// Switching Ultra on plays a short ignition: a shockwave and gold sparks leave the switch, four comets in the seat
// colours run along the composer's rim and take a corner each (the four agents Ultra can call), the rim flares,
// a sheen crosses the box and the word "Ultra" opens in the middle. While an Ultra run works, a gold comet (the
// lead) circles the rim and one comet per agent that is actually working right now follows it.
function syncUltra() {
  // Decoration only: nothing here may ever break rendering, sending or the agent cards.
  try {
    const team = $("btn-team");
    const composer = $("composer");
    const on = currentMode() === "ultra";
    const live = on && state.live;
    const seats = [];
    if (live && view) for (const m of view.members.values()) if (m.status === "working") seats.push(seatOf(m.name) % 4);
    team.classList.toggle("working", live);
    team.querySelectorAll(".team-dots i").forEach((d, i) => d.classList.toggle("lit", seats.includes(i)));
    composer.classList.toggle("ultra", on);
    composer.classList.toggle("ultra-live", live);
    ultraFx.live(live, seats);
  } catch (err) { /* effects are optional */ }
}

const ultraFx = (() => {
  const PAD = 64, PAD_BOTTOM = 18;
  let canvas = null, ctx = null, raf = 0, last = 0, geo = null, colors = null, dark = false;
  let sparks = [], rings = [], glints = [], runners = [];
  let flash = null, sheen = null, bootTimer = 0, titleTimer = 0;
  const orbit = { on: false, s: 0, lead: 0, seat: [0, 0, 0, 0], want: [false, false, false, false], sig: "" };
  const reduced = () => !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const ease = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

  function ensure() {
    if (canvas && canvas.isConnected) return;
    canvas = document.createElement("canvas");
    canvas.className = "ultra-fx";
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.left = -PAD + "px";
    canvas.style.top = -PAD + "px";
    ctx = canvas.getContext("2d");
    $("composer").append(canvas);
  }
  function readColors() {
    const cs = getComputedStyle(document.documentElement);
    const v = (n) => cs.getPropertyValue(n).trim();
    dark = !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    colors = { core: v("--ultra-fx-core"), lead: v("--ultra-fx-lead"), accent: v("--accent"),
               seats: [0, 1, 2, 3].map((i) => v("--seat-glow-" + i)) };
  }
  function measure() {
    const comp = $("composer");
    const w = comp.offsetWidth, h = comp.offsetHeight;
    if (!w || !h) return false;
    const r = parseFloat(getComputedStyle(comp).borderTopLeftRadius) || 0;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = w + PAD * 2, ch = h + PAD + PAD_BOTTOM;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
      canvas.style.width = cw + "px";
      canvas.style.height = ch + "px";
    }
    ctx.setTransform(dpr, 0, 0, dpr, PAD * dpr, PAD * dpr);  // origin at the composer's top-left corner
    const R = { x: -0.5, y: -0.5, w: w + 1, h: h + 1, r: r + 0.5 };  // the 1px gold ring just outside the box
    const sw = R.w - 2 * R.r, sh = R.h - 2 * R.r, arc = Math.PI * R.r / 2;
    const segs = [sw, arc, sh, arc, sw, arc, sh, arc];
    geo = { w, h, r, R, segs, P: segs.reduce((a, b) => a + b, 0) };
    return true;
  }
  // A point on the rim, walking clockwise from the left end of the top edge.
  function at(s) {
    const { R, segs, P } = geo;
    let d = ((s % P) + P) % P;
    let i = 0;
    while (i < 7 && d > segs[i]) { d -= segs[i]; i += 1; }
    const { x, y, w, h, r } = R;
    const arcPt = (cx, cy, a0) => { const a = a0 + (r ? d / r : 0); return [cx + r * Math.cos(a), cy + r * Math.sin(a)]; };
    switch (i) {
      case 0: return [x + r + d, y];
      case 1: return arcPt(x + w - r, y + r, -Math.PI / 2);
      case 2: return [x + w, y + r + d];
      case 3: return arcPt(x + w - r, y + h - r, 0);
      case 4: return [x + w - r - d, y + h];
      case 5: return arcPt(x + r, y + h - r, Math.PI / 2);
      case 6: return [x, y + h - r - d];
      default: return arcPt(x + r, y + r, Math.PI);
    }
  }
  function cornerS() {
    const g = geo.segs;
    let acc = 0;
    const out = [];
    for (let i = 0; i < 8; i++) { if (i % 2 === 1) out.push(acc + g[i] / 2); acc += g[i]; }
    return [out[3], out[0], out[1], out[2]];  // top-left, top-right, bottom-right, bottom-left
  }
  function bottomS(px) {
    const g = geo.segs, R = geo.R;
    const along = Math.min(g[4], Math.max(0, R.x + R.w - R.r - px));
    return g[0] + g[1] + g[2] + g[3] + along;
  }

  function burst(x, y, n, palette, speed, now, upward) {
    for (let k = 0; k < n; k++) {
      const a = upward ? -Math.PI / 2 + (Math.random() - 0.5) * Math.PI * 1.7 : Math.random() * Math.PI * 2;
      const v = speed * (0.35 + Math.random() * 0.75);
      sparks.push({ x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, t0: now, life: 420 + Math.random() * 620,
                    w: 0.8 + Math.random() * 1.6, c: palette[k % palette.length] });
    }
  }
  function stroke(x0, y0, x1, y1) { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
  function comet(s, len, dir, color, alpha, head) {
    if (alpha <= 0.01 || len < 1) return;
    const n = Math.max(6, Math.min(48, Math.round(len / 5)));
    ctx.lineCap = "butt";
    ctx.strokeStyle = color;
    let [px, py] = at(s - dir * len);
    for (let i = 1; i <= n; i++) {
      const f = i / n;
      const [x, y] = at(s - dir * len * (1 - f));
      ctx.globalAlpha = alpha * f * f * (dark ? 0.3 : 0.22);
      ctx.lineWidth = 1 + 6 * f;
      stroke(px, py, x, y);
      ctx.globalAlpha = alpha * Math.pow(f, 1.4);
      ctx.lineWidth = 0.6 + 1.7 * f;
      stroke(px, py, x, y);
      px = x; py = y;
    }
    const [hx, hy] = at(s);
    const g = ctx.createRadialGradient(hx, hy, 0, hx, hy, head);
    g.addColorStop(0, colors.core);
    g.addColorStop(0.32, color);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.globalAlpha = alpha;
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(hx, hy, head, 0, Math.PI * 2); ctx.fill();
  }
  function glint(x, y, size, alpha, color) {
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineCap = "round";
    ctx.lineWidth = 1.2;
    stroke(x - size, y, x + size, y);
    stroke(x, y - size, x, y + size);
    ctx.lineWidth = 0.8;
    const d = size * 0.45;
    stroke(x - d, y - d, x + d, y + d);
    stroke(x - d, y + d, x + d, y - d);
  }

  function draw(now, dt) {
    if (!measure()) return;
    const { w, h, r, P } = geo;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
    ctx.globalCompositeOperation = dark ? "lighter" : "source-over";

    if (sheen) {  // a slanted band of light crossing the box
      const t = (now - sheen.t0) / sheen.dur;
      if (t >= 1) sheen = null;
      else if (t > 0) {
        ctx.save();
        ctx.beginPath(); ctx.roundRect(0, 0, w, h, r); ctx.clip();
        const bx = -0.25 * w + 1.5 * w * ease(t) + h * 0.45;
        ctx.transform(1, 0, -0.45, 1, 0, 0);
        const g = ctx.createLinearGradient(bx - 90, 0, bx + 90, 0);
        g.addColorStop(0, "rgba(0,0,0,0)");
        g.addColorStop(0.5, colors.core);
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.globalAlpha = (dark ? 0.16 : 0.3) * Math.sin(Math.PI * t);
        ctx.fillStyle = g;
        ctx.fillRect(bx - 90, 0, 180, h);
        ctx.restore();
      }
    }
    if (flash) {  // the whole rim catches fire once the four have landed
      const t = (now - flash.t0) / flash.dur;
      if (t >= 1) flash = null;
      else if (t > 0) {
        const a = t < 0.12 ? t / 0.12 : Math.pow(1 - (t - 0.12) / 0.88, 1.6);
        ctx.beginPath(); ctx.roundRect(-0.5, -0.5, w + 1, h + 1, r + 0.5);
        ctx.strokeStyle = colors.lead;
        ctx.globalAlpha = a * 0.28; ctx.lineWidth = 8; ctx.stroke();
        ctx.strokeStyle = colors.core;
        ctx.globalAlpha = a; ctx.lineWidth = 1.6; ctx.stroke();
      }
    }

    // the lead and the working agents circling the rim
    const rate = Math.min(1, dt * 3.5);
    orbit.lead += ((orbit.on ? 1 : 0) - orbit.lead) * rate;
    orbit.s += dt * P / 4.6;
    const tail = Math.min(P * 0.14, 150);
    comet(orbit.s, tail, 1, colors.lead, orbit.lead * 0.95, 5.5);
    for (let k = 0; k < 4; k++) {
      const want = orbit.on && orbit.want[k];
      const before = orbit.seat[k];
      orbit.seat[k] += ((want ? 1 : 0) - before) * rate;
      const sk = orbit.s - P * (k + 1) / 5;
      if (want && before < 0.02) {  // an agent just started: flare where it joins the ring
        const [x, y] = at(sk);
        burst(x, y, 10, [colors.seats[k], colors.core], 120, now, false);
        glints.push({ x, y, t0: now, dur: 650, c: colors.seats[k] });
      }
      comet(sk, tail * 0.8, 1, colors.seats[k], orbit.seat[k] * 0.9, 4.5);
    }

    for (const run of runners) {  // ignition: four comets take a corner each
      const t = (now - run.t0) / run.dur;
      if (t <= 0) continue;
      const e = ease(t);
      const sHere = run.from + run.delta * e;
      const len = Math.min(Math.abs(run.delta) * e, 110) * (t > 1 ? Math.max(0, 1 - (t - 1) * 4) : 1);
      comet(sHere, len, Math.sign(run.delta) || 1, colors.seats[run.seat], 1, 6);
      if (t >= 1 && !run.landed) {
        run.landed = true;
        const [x, y] = at(run.from + run.delta);
        burst(x, y, 14, [colors.seats[run.seat], colors.core, colors.lead], 150, now, false);
        glints.push({ x, y, t0: now, dur: 900, c: colors.core });
      }
    }
    runners = runners.filter((run) => now - run.t0 < run.dur * 1.3);

    for (const ring of rings) {
      const t = (now - ring.t0) / ring.dur;
      if (t <= 0 || t >= 1) continue;
      const rr = ring.r0 + (ring.r1 - ring.r0) * ease(t);
      ctx.globalAlpha = (1 - t) * (1 - t) * ring.a;
      ctx.strokeStyle = ring.c;
      ctx.lineWidth = ring.w * (1 - t * 0.6);
      ctx.beginPath(); ctx.ellipse(ring.x, ring.y, rr, rr * ring.sy, 0, 0, Math.PI * 2); ctx.stroke();
    }
    rings = rings.filter((ring) => now - ring.t0 < ring.dur);

    for (const gl of glints) {
      const t = (now - gl.t0) / gl.dur;
      if (t <= 0 || t >= 1) continue;
      glint(gl.x, gl.y, 3 + 7 * Math.sin(Math.PI * Math.min(1, t * 1.4)), Math.sin(Math.PI * t), gl.c);
    }
    glints = glints.filter((gl) => now - gl.t0 < gl.dur);

    const drag = Math.pow(0.05, dt);
    ctx.lineCap = "round";
    for (const p of sparks) {
      const age = (now - p.t0) / p.life;
      if (age >= 1) continue;
      p.vx *= drag; p.vy = p.vy * drag + 140 * dt;
      p.x += p.vx * dt; p.y += p.vy * dt;
      ctx.globalAlpha = Math.pow(1 - age, 1.3);
      ctx.strokeStyle = p.c;
      ctx.lineWidth = p.w;
      stroke(p.x, p.y, p.x - p.vx * 0.035, p.y - p.vy * 0.035);
    }
    sparks = sparks.filter((p) => now - p.t0 < p.life);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }
  function busy() {
    return orbit.on || orbit.lead > 0.01 || orbit.seat.some((a) => a > 0.01) || sparks.length || rings.length ||
      glints.length || runners.length || flash || sheen;
  }
  function frame(now) {
    raf = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
    last = now;
    try { draw(now, dt); } catch (err) { sparks = []; rings = []; glints = []; runners = []; flash = sheen = null; orbit.on = false; orbit.lead = 0; orbit.seat = [0, 0, 0, 0]; }
    if (busy()) raf = requestAnimationFrame(frame);
    else {
      last = 0;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }
  function kick() { if (!raf) raf = requestAnimationFrame(frame); }

  function title() {
    const comp = $("composer");
    comp.querySelectorAll(".ultra-title").forEach((n) => n.remove());
    const box = el("div", "ultra-title");
    box.setAttribute("aria-hidden", "true");
    const row = el("div", "ut-row");
    row.append(el("span", "ut-line"), el("span", "ut-word", "Ultra"), el("span", "ut-line"));
    box.append(row, el("span", "ut-sub", "Lead agent · up to 4 in parallel"));
    comp.append(box);
    comp.classList.remove("ultra-booting");
    void comp.offsetWidth;
    comp.classList.add("ultra-booting");
    if (bootTimer) clearTimeout(bootTimer);
    if (titleTimer) clearTimeout(titleTimer);
    bootTimer = setTimeout(() => { bootTimer = 0; comp.classList.remove("ultra-booting"); }, 1700);
    titleTimer = setTimeout(() => { titleTimer = 0; box.remove(); }, 2000);
  }

  function ignite() {
    if (reduced()) return;
    ensure();
    readColors();
    if (!measure()) return;
    const team = $("btn-team");
    team.classList.remove("ultra-ignite");
    void team.offsetWidth;
    team.classList.add("ultra-ignite");
    setTimeout(() => team.classList.remove("ultra-ignite"), 1000);
    const cr = $("composer").getBoundingClientRect(), tr = team.getBoundingClientRect();
    const sx = tr.left + tr.width / 2 - cr.left, sy = tr.top + tr.height / 2 - cr.top;
    const now = performance.now();
    rings.push({ x: sx, y: sy, t0: now, dur: 750, r0: 8, r1: 130, sy: 0.5, w: 2, a: 1, c: colors.lead });
    rings.push({ x: sx, y: sy, t0: now + 110, dur: 850, r0: 6, r1: 80, sy: 0.5, w: 1.2, a: 0.8, c: colors.core });
    burst(sx, sy, 64, [colors.core, colors.lead, colors.accent, ...colors.seats], 330, now, true);
    const s0 = bottomS(sx);
    let landAt = 0;
    cornerS().forEach((target, k) => {
      let d = (((target - s0) % geo.P) + geo.P) % geo.P;
      if (d > geo.P / 2) d -= geo.P;
      const run = { seat: k, from: s0, delta: d, t0: now + 120 + k * 70, dur: 720 + Math.abs(d) / geo.P * 700, landed: false };
      landAt = Math.max(landAt, run.t0 + run.dur);
      runners.push(run);
    });
    flash = { t0: landAt - 40, dur: 1000 };
    sheen = { t0: landAt - 160, dur: 900 };
    title();
    kick();
  }

  function live(on, seats) {
    const wantOn = on && !reduced();
    const want = [0, 1, 2, 3].map((k) => seats.includes(k));
    const sig = wantOn + ":" + want.join(",");
    if (sig === orbit.sig) return;
    orbit.sig = sig;
    orbit.on = wantOn;
    orbit.want = want;
    if (!wantOn && !busy()) return;
    ensure();
    if (!colors || wantOn) readColors();
    kick();
  }

  const safe = (fn) => (...args) => { try { fn(...args); } catch (err) { /* effects are optional */ } };
  return { ignite: safe(ignite), live: safe(live) };
})();

// ------------------------------------------------------------------------------------------ reasoning effort
function effectiveLeadEffort(value) {
  return value === "max" ? "xhigh" : value;
}
function effortFor(mode) {
  if (state.current && EFFORTS.some(([v]) => v === state.sessionEfforts[state.current])) {
    return state.sessionEfforts[state.current];
  }
  const saved = store.get("effort." + mode);
  return EFFORTS.some(([v]) => v === saved) ? saved : DEFAULT_EFFORT[mode];
}
function renderEffortButton() {
  const value = effortFor(currentMode());
  const level = EFFORTS.findIndex(([v]) => v === value);
  const label = $("effort-label");
  const nextText = EFFORT_TEXT[value];
  if (label.textContent !== nextText) {
    label.textContent = nextText;
    label.classList.remove("ep-swap", "ep-ultra-bloom");
    void label.offsetWidth;
    label.classList.add(value === "max" ? "ep-ultra-bloom" : "ep-swap");
  }
  label.classList.toggle("is-top", value === "xhigh" || value === "max");
  label.classList.toggle("is-max", value === "max");
  document.querySelectorAll("#btn-effort .effort-bars i").forEach((bar, i) => bar.classList.toggle("on", i <= level && level > 0));
  $("btn-effort").title = "Reasoning effort: " + nextText;
}
function setEffort(value) {
  const mode = currentMode();
  if (!EFFORTS.some(([v]) => v === value)) return false;
  if (state.current) {
    state.sessionEfforts[state.current] = value;
    if (view && view.sid === state.current) view.effortUserPicked = true;
  } else {
    if (value === DEFAULT_EFFORT[mode]) store.set("effort." + mode, "");
    else store.set("effort." + mode, value);
  }
  renderEffortButton();
  return true;
}

function openEffortPopover() {
  if (document.querySelector(".effort-pop")) { closeMenus(); return; }
  closeMenus();
  const mode = currentMode();
  const pop = el("div", "menu effort-pop");
  pop.setAttribute("role", "dialog");
  pop.setAttribute("aria-label", "Reasoning effort");

  const head = el("div", "ep-head");
  const spacer = el("span", "ep-spacer");
  spacer.setAttribute("aria-hidden", "true");

  const big = el("span", "ep-level");
  const model = state.status && state.status.model ? state.status.model.settings.label : "Local model";
  const baseSub = model + " · " + MODE_TEXT[mode];
  const sub = el("span", "ep-sub", baseSub);

  const reset = el("button", "ep-reset");
  reset.type = "button";
  reset.title = "Reset to default (" + EFFORT_TEXT[DEFAULT_EFFORT[mode]] + ")";
  reset.setAttribute("aria-label", reset.title);
  reset.append(icon("reset"));

  head.append(spacer, big, reset);

  const track = el("div", "ep-track");
  track.tabIndex = 0;
  track.setAttribute("role", "slider");
  track.setAttribute("aria-label", "Reasoning effort");
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", "4");
  const fill = el("span", "ep-fill");
  const fx = document.createElement("canvas");
  fx.className = "ep-fx";
  fx.setAttribute("aria-hidden", "true");
  fill.append(fx);
  const knob = el("span", "ep-knob");
  track.append(fill);
  const stops = EFFORTS.map(([, label], i) => {
    const s = el("span", "ep-stop");
    s.style.setProperty("--k", String(i / 4));
    s.title = label;
    track.append(s);
    return s;
  });
  track.append(knob);
  const noteEl = view && view.hasUser ? el("span", "ep-note", "Changing effort mid-chat clears warm cache") : null;
  if (noteEl) pop.append(head, sub, track, noteEl);
  else pop.append(head, sub, track);

  let visualP = EFFORTS.findIndex(([v]) => v === effortFor(currentMode())) / 4;
  let subTimer = 0;
  function flashSub(text, ms) {
    if (subTimer) clearTimeout(subTimer);
    sub.textContent = text;
    sub.classList.add("flash");
    subTimer = setTimeout(() => {
      subTimer = 0;
      sub.textContent = baseSub;
      sub.classList.remove("flash");
    }, ms || 1750);
  }

  let prevLevel = EFFORTS.findIndex(([v]) => v === effortFor(currentMode()));
  let redrawFx = null;
  let burstFlash = 0;
  let burstTimer = 0;
  function triggerUltraBurst() {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    burstFlash = 1;
    big.classList.remove("ep-ultra-bloom");
    void big.offsetWidth;
    big.classList.add("ep-ultra-bloom");
    knob.classList.remove("ultra-pop");
    void knob.offsetWidth;
    knob.classList.add("ultra-pop");
    const oldBurst = knob.querySelector(".ep-burst");
    if (oldBurst) oldBurst.remove();
    const burst = el("span", "ep-burst");
    burst.setAttribute("aria-hidden", "true");
    burst.append(el("span", "ep-burst-ring"));
    const colors = ["var(--foil)", "var(--foil-light)"];
    const r0 = ((knob.offsetWidth || 28) / 2) + 2;
    for (let k = 0; k < 12; k++) {
      const ang = (k / 12) * Math.PI * 2 + (k % 2 === 0 ? -0.09 : 0.11);
      const r1 = r0 + 13 + (k % 3) * 5;
      const dot = el("span", "ep-burst-dot");
      dot.style.setProperty("--sx", (Math.cos(ang) * r0).toFixed(1) + "px");
      dot.style.setProperty("--sy", (Math.sin(ang) * r0).toFixed(1) + "px");
      dot.style.setProperty("--ex", (Math.cos(ang) * r1).toFixed(1) + "px");
      dot.style.setProperty("--ey", (Math.sin(ang) * r1).toFixed(1) + "px");
      dot.style.setProperty("--sz", (k % 2 === 0 ? 6.2 : 3.8) + "px");
      dot.style.setProperty("--c", colors[k % colors.length]);
      dot.style.setProperty("--d", (k % 4) * 14 + "ms");
      burst.append(dot);
    }
    knob.append(burst);
    if (burstTimer) clearTimeout(burstTimer);
    burstTimer = setTimeout(() => {
      burstTimer = 0;
      if (burst.isConnected) burst.remove();
    }, 620);
  }
  function paint(pOverride) {
    const value = effortFor(currentMode());
    const i = EFFORTS.findIndex(([v]) => v === value);
    const p = pOverride === undefined ? i / 4 : pOverride;
    const hasStars = i >= 3;
    visualP = p;
    pop.dataset.level = String(i);
    pop.dataset.stars = String(hasStars);
    big.textContent = EFFORT_TEXT[value];
    track.dataset.empty = String(p <= 0.004);
    track.style.setProperty("--p", p.toFixed(4));
    stops.forEach((s, j) => s.classList.toggle("passed", j / 4 <= p - 0.02));
    track.setAttribute("aria-valuenow", String(i));
    track.setAttribute("aria-valuetext", EFFORT_TEXT[value]);
    reset.classList.toggle("at-default", value === DEFAULT_EFFORT[currentMode()]);
    if (noteEl && view && view.hasUser) {
      const prevRaw = view.lastEffort || DEFAULT_EFFORT[currentMode()];
      const changed = effectiveLeadEffort(value) !== effectiveLeadEffort(prevRaw);
      const longCtx = (view.lastPromptTokens || 0) >= 10000;
      noteEl.classList.toggle("warn", changed && longCtx);
      noteEl.textContent = changed && longCtx
        ? "Will re-read " + fmtK(view.lastPromptTokens) + " tokens on send (confirm before sending)"
        : "Changing effort mid-chat clears warm cache";
    }
    if (i === 3 && prevLevel !== 3) flashSub("Thinks deeply · takes longer", 1800);
    if (i === 4 && prevLevel !== 4) {
      flashSub("3 parallel attempts · verified synthesis", 2000);
      triggerUltraBurst();
    }
    prevLevel = i;
    if (redrawFx) redrawFx();
  }
  function pick(v) {
    if (setEffort(v)) paint();
  }
  reset.addEventListener("click", () => {
    if (effortFor(currentMode()) !== DEFAULT_EFFORT[currentMode()]) {
      pick(DEFAULT_EFFORT[currentMode()]);
      flashSub("Reset to " + EFFORT_TEXT[DEFAULT_EFFORT[currentMode()]], 1400);
    }
  });

  // Continuous 1:1 drag tracking aligned with knob center across all 5 stops (Off through Max).
  const ratioAt = (x) => {
    const r = track.getBoundingClientRect();
    const pad = (knob.offsetWidth || 28) / 2;
    return Math.max(0, Math.min(1, (x - r.left - pad) / Math.max(1, r.width - 2 * pad)));
  };
  let dragging = false;
  const moveTo = (x) => {
    const raw = ratioAt(x);
    const i = Math.max(0, Math.min(4, Math.round(raw * 4)));
    const v = EFFORTS[i][0];
    if (v !== effortFor(currentMode())) setEffort(v);
    paint(raw);
  };
  track.addEventListener("pointerdown", (e) => {
    dragging = true;
    track.setPointerCapture(e.pointerId);
    track.classList.add("dragging");
    moveTo(e.clientX);
  });
  track.addEventListener("pointermove", (e) => { if (dragging) moveTo(e.clientX); });
  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    track.classList.remove("dragging");
    paint();
  };
  track.addEventListener("pointerup", endDrag);
  track.addEventListener("pointercancel", endDrag);
  track.addEventListener("keydown", (e) => {
    const i = EFFORTS.findIndex(([v]) => v === effortFor(currentMode()));
    if (e.key === "ArrowRight" || e.key === "ArrowUp") { e.preventDefault(); pick(EFFORTS[Math.min(4, i + 1)][0]); }
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") { e.preventDefault(); pick(EFFORTS[Math.max(0, i - 1)][0]); }
    if (e.key === "Home") { e.preventDefault(); pick("off"); }
    if (e.key === "End") { e.preventDefault(); pick("max"); }
    if (e.key === "Enter") { e.preventDefault(); closeMenus(); $("input").focus(); }
  });
  paint();
  const btn = $("btn-effort");
  const rect = btn.getBoundingClientRect();
  document.body.append(pop);
  const left = Math.max(12, Math.min(rect.right - pop.offsetWidth, window.innerWidth - pop.offsetWidth - 12));
  pop.style.left = left + "px";
  pop.style.bottom = (window.innerHeight - rect.top + 8) + "px";
  btn.setAttribute("aria-expanded", "true");
  state.menuOpen = true;
  track.focus();

  // The rail is painted in CSS. The canvas carries only moving flecks and the short Max flash.
  let rafId = 0;
  const ctx2d = fx.getContext ? fx.getContext("2d") : null;
  if (ctx2d) {
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const w0 = track.clientWidth || 232;
    const stars = Array.from({ length: 18 }, (_, idx) => ({
      x: ((idx * 41.7 + 13) % 100) / 100 * w0,
      y: 0.16 + (((idx * 67.3 + 19) % 100) / 100) * 0.68,
      r: idx % 5 === 0 ? 1.25 : (idx % 3 === 0 ? 0.92 : 0.62),
      warpV: 88 + (idx % 5) * 12,
      driftX: ((idx % 7) - 3) * 0.65,
      driftY: ((idx % 5) - 2) * 0.012,
      phase: idx * 1.27,
      twinkle: 1.5 + (idx % 4) * 0.45,
    }));
    const palette = getComputedStyle(pop);
    const foil = ["--foil", "--foil-light"].map(key => palette.getPropertyValue(key).trim());
    let starMix = pop.dataset.stars === "true" ? 1 : 0;
    let warpMix = 1;
    let lastTs = 0;
    const draw = (ts) => {
      const w = track.clientWidth || 232;
      const h = track.clientHeight || 24;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (fx.width !== Math.round(w * dpr) || fx.height !== Math.round(h * dpr)) {
        fx.width = Math.round(w * dpr);
        fx.height = Math.round(h * dpr);
        fx.style.width = w + "px";
      }
      const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
      lastTs = ts;
      const t = ts / 1000;
      const targetStars = pop.dataset.stars === "true" ? 1 : 0;
      const targetWarp = 1;
      if (reduced) {
        starMix = targetStars;
        warpMix = targetWarp;
        burstFlash = 0;
      } else {
        starMix += (targetStars - starMix) * Math.min(1, dt * 7.0);
        warpMix += (targetWarp - warpMix) * Math.min(1, dt * 6.5);
        if (burstFlash > 0.004) burstFlash *= Math.exp(-dt * 4.8);
        else burstFlash = 0;
      }

      ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx2d.clearRect(0, 0, w, h);

      const knobCenter = 14 + (w - 28) * visualP;
      if (burstFlash > 0.01 && pop.dataset.level === "4") {
        const flash = ctx2d.createRadialGradient(knobCenter, h / 2, 2, knobCenter, h / 2, w * 0.55);
        flash.addColorStop(0, foil[1]);
        flash.addColorStop(1, "transparent");
        ctx2d.globalAlpha = burstFlash * 0.68;
        ctx2d.fillStyle = flash;
        ctx2d.fillRect(0, 0, w, h);
        ctx2d.globalAlpha = 1;
      }

      if (targetStars && starMix > 0.004) {
        const spawnEdge = Math.max(24, knobCenter);
        for (let k = 0; k < stars.length; k++) {
          const st = stars[k];
          if (!reduced) {
            const vx = -st.warpV * warpMix + st.driftX * (1 - warpMix);
            st.x += vx * dt;
            if (warpMix > 0.2) {
              if (st.x < -5) {
                st.x = spawnEdge + 4 + ((k * 17.3 + t * 47) % 36);
                st.y = 0.16 + (((k * 53.1 + t * 23) % 100) / 100) * 0.68;
              } else if (st.x > spawnEdge + 44) {
                st.x = Math.random() * spawnEdge;
              }
            } else {
              if (st.x < 4) st.x = w - 8;
              if (st.x > w - 4) st.x = 8;
              st.y += st.driftY * dt;
              if (st.y < 0.16 || st.y > 0.84) st.driftY = -st.driftY;
            }
          }
          if (st.x > spawnEdge + 4) continue;
          const tw = reduced ? 0.8 : (0.42 + 0.58 * (0.5 + 0.5 * Math.sin(t * st.twinkle + st.phase)));
          const alpha = starMix * tw;
          const px = st.x;
          const py = st.y * h;
          const r = st.r * 1.75;
          ctx2d.save();
          ctx2d.translate(px, py);
          ctx2d.rotate(st.phase);
          ctx2d.globalAlpha = alpha;
          ctx2d.fillStyle = foil[k % 2];
          ctx2d.beginPath();
          ctx2d.moveTo(-r, -r * 0.4);
          ctx2d.lineTo(r * 0.36, -r);
          ctx2d.lineTo(r, r * 0.55);
          ctx2d.lineTo(-r * 0.52, r * (k % 3 ? 0.85 : 0.28));
          ctx2d.closePath();
          ctx2d.fill();
          ctx2d.restore();
        }
      }
      if (!reduced && pop.isConnected) rafId = requestAnimationFrame(draw);
    };
    if (reduced) redrawFx = () => { if (pop.isConnected) draw(performance.now()); };
    rafId = requestAnimationFrame(draw);
  }
  pop._cleanup = () => {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    if (subTimer) clearTimeout(subTimer);
    subTimer = 0;
    if (burstTimer) clearTimeout(burstTimer);
    burstTimer = 0;
  };
}

// ------------------------------------------------------------------------------------------ slash commands
const SLASH_COMMANDS = [
  ["btw", "Ask a side question", "text"],
  ["new", "Start a new chat", "plus"],
  ["web", "Toggle web search", "globe"],
  ["effort", "Choose reasoning effort", "flask"],
  ["plan", "Show or hide the current plan", "list"],
  ["stop", "Stop the current task", "stop"],
];
let slashIndex = 0;
let btwCard = null;

function readSlash(value) {
  const match = /^\/([a-z]+)(?:\s+([\s\S]*))?$/i.exec(value);
  const name = match?.[1].toLowerCase();
  return SLASH_COMMANDS.some(([command]) => command === name)
    ? { name, argument: (match[2] || "").trim() } : null;
}

function slashMenuOpen() { return !$("slash-menu").classList.contains("hidden"); }

function closeSlashMenu() {
  if (!slashMenuOpen()) return;
  $("slash-menu").classList.add("hidden");
  $("input").removeAttribute("aria-activedescendant");
  renderComposer();
}

function highlightSlash(index, scroll = false) {
  const rows = Array.from($("slash-menu").children);
  slashIndex = (index + rows.length) % rows.length;
  rows.forEach((row, i) => row.setAttribute("aria-selected", String(i === slashIndex)));
  const active = rows[slashIndex];
  $("input").setAttribute("aria-activedescendant", active.id);
  if (scroll) active.scrollIntoView({ block: "nearest" });
}

function renderSlashMenu() {
  const match = /^\/([^\s/]*)$/.exec($("input").value);
  if (!match) { closeSlashMenu(); return; }
  const query = match[1].toLowerCase();
  const matches = SLASH_COMMANDS.filter(([name]) => {
    let at = 0;
    for (const ch of name) if (ch === query[at]) at += 1;
    return at === query.length;
  });
  matches.sort(([a], [b]) => Number(b.startsWith(query)) - Number(a.startsWith(query)));
  if (!matches.length) { closeSlashMenu(); return; }
  if (state.menuOpen) closeMenus();
  const menu = $("slash-menu");
  const rows = matches.map(([name, description, glyph], i) => {
    const row = el("button", "slash-option");
    row.id = "slash-" + name;
    row.type = "button";
    row.tabIndex = -1;
    row.setAttribute("role", "option");
    row.append(icon(glyph), el("code", "", "/" + name), el("span", "", description));
    row.addEventListener("pointerenter", () => highlightSlash(i));
    row.addEventListener("mousedown", (e) => e.preventDefault());
    row.addEventListener("click", (e) => { e.stopPropagation(); runSlash(name); });
    return row;
  });
  menu.replaceChildren(...rows);
  menu.scrollTop = 0;
  menu.classList.remove("hidden");
  highlightSlash(0);
}

function runSlash(name, argument = "") {
  const input = $("input");
  closeSlashMenu();
  closeMenus();
  if (name === "btw") {
    if (!argument) {
      input.value = "/btw ";
      autoGrow();
      input.focus();
      input.setSelectionRange(input.value.length, input.value.length);
    } else {
      askSideQuestion(argument);
    }
    return;
  }
  if (argument) { toast("Use /" + name + " on its own", { error: true }); return; }
  input.value = "";
  autoGrow();
  input.focus();
  switch (name) {
    case "new": newSession(); break;
    case "web":
      $("btn-web").click();
      toast(state.webSearch ? "Web search on" : "Web search off");
      break;
    case "effort": openEffortPopover(); break;
    case "plan":
      if (view?.todo.length) $("plan-head").click();
      else toast("No plan in this chat yet");
      break;
    case "stop":
      if (state.live) stopCurrent();
      else toast("No task is running in this chat");
      break;
  }
}

function sidePath(card) {
  return "/api/sessions/" + card.sid + "/btw" + (card.id ? "/" + card.id : "");
}

function cancelSideRequest(card) {
  return api(sidePath(card) + "/cancel", {}, { keepalive: true }).catch(() => {
    // The card is already gone. A disconnected request also has a server deadline.
  });
}

function closeSideCard() {
  const card = btwCard;
  if (!card) return;
  btwCard = null;
  clearTimeout(card.timer);
  $("btw-card").classList.add("hidden");
  $("btw-card").replaceChildren();
  if (card.id) cancelSideRequest(card);
}

function sideStatus(card, text, failed = false) {
  card.status.textContent = text;
  card.status.classList.toggle("failed", failed);
}

async function askSideQuestion(question) {
  const sid = state.current;
  if (!sid) { toast("Open a chat before asking a side question", { error: true }); return; }
  closeSideCard();
  const card = { sid, id: null, timer: null, failures: 0 };
  btwCard = card;
  const container = $("btw-card");
  const head = el("div", "btw-head");
  card.answer = el("p", "btw-answer");
  card.status = el("p", "btw-status");
  card.status.setAttribute("role", "status");
  card.copy = iconAction("copy", "Copy side answer", () => copyText(card.answer.textContent, card.copy));
  card.copy.disabled = true;
  const close = iconAction("close", "Close side question", () => { closeSideCard(); $("input").focus(); });
  head.append(el("strong", "", "Side question"), card.copy, close);
  const body = el("div", "btw-body");
  body.append(el("p", "btw-question", question), card.answer, card.status);
  container.append(head, body);
  container.classList.remove("hidden");
  sideStatus(card, "Sending…");
  $("input").value = "";
  autoGrow();
  $("input").focus();
  try {
    const result = await api(sidePath(card), { text: question });
    card.id = result.id;
    if (btwCard !== card) { cancelSideRequest(card); return; }
    await pollSideQuestion(card);
  } catch (e) {
    if (btwCard === card) sideStatus(card, e.message, true);
  }
}

async function pollSideQuestion(card) {
  try {
    const result = await api(sidePath(card));
    if (btwCard !== card) return;
    card.failures = 0;
    if (card.answer.textContent !== result.answer) card.answer.textContent = result.answer;
    card.copy.disabled = !result.answer;
    const labels = { queued: "Waiting for a seat or reading the chat…", thinking: "Thinking…",
                     writing: "Writing…", done: "" };
    sideStatus(card, result.error || labels[result.status] || "", result.status === "failed");
    if (result.status === "done" || result.status === "failed") return;
  } catch (e) {
    if (btwCard !== card) return;
    if (e.status || ++card.failures >= 3) { sideStatus(card, e.message, true); return; }
    sideStatus(card, "Reconnecting…");
  }
  card.timer = setTimeout(() => pollSideQuestion(card), 350);
}

// ------------------------------------------------------------------------------------------ image attachments + lightbox
const MAX_ATTACHMENTS = 4;
const MAX_IMAGE_EDGE = 1536;
const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
const SAFE_IMAGE_DATA_URL_RE = /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/;

let lightboxOpen = false;
function openLightbox(dataUrl, name) {
  if (!SAFE_IMAGE_DATA_URL_RE.test(String(dataUrl || ""))) return;
  $("lightbox-name").textContent = name || "Image";
  const img = $("lightbox-img");
  img.src = dataUrl;
  img.alt = name || "Image preview";
  $("lightbox").classList.remove("hidden");
  lightboxOpen = true;
}
function closeLightbox() {
  lightboxOpen = false;
  $("lightbox").classList.add("hidden");
  $("lightbox-img").removeAttribute("src");
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read image"));
    reader.readAsDataURL(file);
  });
}

function dataUrlByteLength(dataUrl) {
  const idx = dataUrl.indexOf(",");
  if (idx < 0) return 0;
  const b64 = dataUrl.slice(idx + 1);
  const pad = b64.endsWith("==") ? 2 : (b64.endsWith("=") ? 1 : 0);
  return Math.floor((b64.length * 3) / 4) - pad;
}

async function resizeImageFile(file) {
  const mime = String(file.type || "").toLowerCase();
  if (!["image/png", "image/jpeg", "image/webp", "image/gif"].includes(mime)) {
    throw new Error("Unsupported image format (use PNG, JPEG, WebP or GIF)");
  }
  const rawUrl = await readFileAsDataUrl(file);
  if (mime === "image/gif") {
    if (file.size > MAX_IMAGE_BYTES) throw new Error("GIF is larger than 4 MB");
    if (!SAFE_IMAGE_DATA_URL_RE.test(rawUrl)) throw new Error("Invalid image data");
    return { data_url: rawUrl, name: file.name || "image.gif", bytes: file.size };
  }
  const img = await new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Could not decode image"));
    im.src = rawUrl;
  });
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const longest = Math.max(w, h);
  if (longest <= MAX_IMAGE_EDGE && file.size <= 1.5 * 1024 * 1024 && SAFE_IMAGE_DATA_URL_RE.test(rawUrl)) {
    return { data_url: rawUrl, name: file.name || "image.png", bytes: file.size };
  }
  const scale = longest > MAX_IMAGE_EDGE ? MAX_IMAGE_EDGE / longest : 1;
  const cw = Math.max(1, Math.round(w * scale));
  const ch = Math.max(1, Math.round(h * scale));
  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, cw, ch);
  let outMime = mime === "image/png" ? "image/png" : "image/jpeg";
  let outUrl = outMime === "image/png" ? canvas.toDataURL("image/png") : canvas.toDataURL("image/jpeg", 0.86);
  if (outMime === "image/png" && dataUrlByteLength(outUrl) > 1.8 * 1024 * 1024) {
    outMime = "image/jpeg";
    outUrl = canvas.toDataURL("image/jpeg", 0.86);
  }
  const bytes = dataUrlByteLength(outUrl);
  if (bytes > MAX_IMAGE_BYTES) {
    outUrl = canvas.toDataURL("image/jpeg", 0.72);
  }
  const finalBytes = dataUrlByteLength(outUrl);
  if (finalBytes > MAX_IMAGE_BYTES || !SAFE_IMAGE_DATA_URL_RE.test(outUrl)) {
    throw new Error("Image is still larger than 4 MB after resizing");
  }
  return { data_url: outUrl, name: file.name || (outMime === "image/png" ? "image.png" : "image.jpg"), bytes: finalBytes };
}

function renderAttachStrip() {
  const strip = $("attach-strip");
  if (!strip) return;
  strip.replaceChildren();
  strip.classList.toggle("hidden", !state.pendingImages.length);
  state.pendingImages.forEach((item, idx) => {
    const card = el("div", "attach-thumb");
    const img = document.createElement("img");
    img.src = item.data_url;
    img.alt = item.name || "Attached image";
    img.title = item.name || "Click to preview";
    img.addEventListener("click", () => openLightbox(item.data_url, item.name));
    const rm = el("button", "attach-remove");
    rm.type = "button";
    rm.setAttribute("aria-label", "Remove image");
    rm.title = "Remove";
    rm.append(icon("close"));
    rm.addEventListener("click", (e) => {
      e.stopPropagation();
      state.pendingImages.splice(idx, 1);
      renderAttachStrip();
      renderComposer();
    });
    card.append(img, rm);
    strip.append(card);
  });
}

async function addPendingImages(fileList) {
  const files = Array.from(fileList || []).filter((f) => f && String(f.type || "").startsWith("image/"));
  if (!files.length) return;
  const room = MAX_ATTACHMENTS - state.pendingImages.length;
  if (room <= 0) {
    toast("You can attach up to " + MAX_ATTACHMENTS + " images per message", { error: true });
    return;
  }
  const batch = files.slice(0, room);
  if (files.length > room) {
    toast("Only the first " + room + " image(s) were added (max " + MAX_ATTACHMENTS + ")");
  }
  for (const file of batch) {
    try {
      const processed = await resizeImageFile(file);
      state.pendingImages.push(processed);
    } catch (e) {
      toast(e.message || "Could not attach image", { error: true });
    }
  }
  renderAttachStrip();
  renderComposer();
}

function needsEffortConfirm(mode, effort, checkEffortSwitch) {
  if (!checkEffortSwitch || !view || !view.hasUser || (view.lastPromptTokens || 0) < 10000) return false;
  const prevRaw = view.lastEffort || DEFAULT_EFFORT[mode];
  return effectiveLeadEffort(effort) !== effectiveLeadEffort(prevRaw);
}
async function prepareSendGuards(mode, chosenEffort, { checkEffortSwitch = true, hasImages = false, locked = false } = {}) {
  let effort = chosenEffort;
  let nextMode = mode;
  if (needsEffortConfirm(mode, effort, checkEffortSwitch)) {
    const prevRaw = view.lastEffort || DEFAULT_EFFORT[mode];
    const estSec = Math.max(15, Math.round(view.lastPromptTokens / 450));
    const estText = estSec < 90 ? ("~" + estSec + "s") : ("~" + (estSec / 60).toFixed(1) + " min");
    const choice = await confirmChoiceDialog(
      "Switch reasoning effort?",
      "You changed effort from " + (EFFORT_TEXT[prevRaw] || prevRaw) + " to " + (EFFORT_TEXT[effort] || effort)
        + ". This chat already has " + fmtK(view.lastPromptTokens)
        + " tokens — switching clears the warm cache and re-reads from scratch (est. " + estText + " extra).",
      "Keep " + (EFFORT_TEXT[prevRaw] || prevRaw) + " & send",
      "Switch to " + (EFFORT_TEXT[effort] || effort),
    );
    if (choice === "cancel") return null;
    if (choice === "ok") {
      setEffort(prevRaw);
      effort = prevRaw;
    }
  }
  if (hasImages) {
    if (nextMode === "ultra" && locked) {
      toast("Ultra chats need Balanced mode (5 slots). Start a Chat or Work session to attach images.", { error: true });
      return null;
    }
    // The server moves the engine to Vision by itself; only Ultra / Max cannot read images.
    const needDowngradeMode = nextMode === "ultra" && !locked;
    const needDowngradeEffort = effort === "max";
    if (needDowngradeMode || needDowngradeEffort) {
      const notes = [];
      if (needDowngradeMode) notes.push("This new chat will start in Work mode instead of Ultra.");
      if (needDowngradeEffort) notes.push("Reasoning effort will step down from Max to Extra High.");
      const ok = await confirmDialog("Send images?", notes.join(" ") + " Ultra and Max cannot read images.",
        "Continue & send");
      if (!ok) return null;
      if (needDowngradeMode) {
        nextMode = "solo";
        if (state.meta) {
          state.meta = await api("/api/sessions/" + state.meta.id + "/mode", { mode: "solo" });
        }
        state.composerMode = "solo";
      }
      if (needDowngradeEffort) {
        effort = "xhigh";
        setEffort("xhigh");
      }
    }
    return { effort, mode: nextMode };
  }
  return { effort, mode: nextMode };
}

async function send(stopIfLive = false) {
  const input = $("input");
  if (slashMenuOpen()) {
    $("slash-menu").children[slashIndex].click();
    return;
  }
  const slash = readSlash(input.value);
  if (slash) { runSlash(slash.name, slash.argument); return; }
  if (state.live) { if (stopIfLive) stopCurrent(); return; }
  const draft = input.value;
  const text = draft.trim();
  const pendingImgs = state.pendingImages.slice();
  const hasImages = pendingImgs.length > 0;
  if (!text && !hasImages) return;
  $("send").disabled = true;
  try {
    const preMode = state.current ? currentMode() : state.composerMode;
    const locked = !!(state.meta && view && view.hasUser);
    let finalEffort = effortFor(preMode);
    let finalMode = preMode;
    const needGuard = needsEffortConfirm(preMode, finalEffort, !!state.current)
      || (hasImages && (preMode === "ultra" || finalEffort === "max"));
    if (needGuard) {
      const guarded = await prepareSendGuards(preMode, finalEffort, {
        checkEffortSwitch: !!state.current,
        hasImages,
        locked,
      });
      if (!guarded) return;
      finalEffort = guarded.effort;
      finalMode = guarded.mode;
    }
    let sid = state.current;
    if (!sid) {
      const meta = await api("/api/sessions", { mode: finalMode, title: "" });
      sid = meta.id;
      state.sessionEfforts[sid] = finalEffort;
      await openSession(sid);
    }
    const mode = currentMode();
    const payload = { text, effort: finalEffort, web_search: !!state.webSearch };
    if (mode === "ultra" && state.requireTeam) payload.require_team = true;
    if (hasImages) payload.images = pendingImgs.map(({ data_url, name }) => ({ data_url, name }));
    noteProfileSwitch((await api("/api/sessions/" + sid + "/message", payload) || {}).profile_switch);
    if (state.current !== sid) { refreshSessions(true); return; }
    if (input.value === draft) input.value = "";
    if (hasImages) {
      state.pendingImages = [];
      renderAttachStrip();
    }
    state.requireTeam = false;
    autoGrow();
    state.live = true;
    renderHeader();
    pollLive();
    refreshSessions(true);
    refreshStatus();
  } catch (e) {
    toast(e.message, { error: true });
  } finally {
    renderComposer();
  }
}

async function stopCurrent() {
  if (!state.current) return;
  try { await api("/api/sessions/" + state.current + "/stop", {}); toast("Stopping after the current step"); } catch (e) { toast(e.message, { error: true }); }
}

function autoGrow() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(240, t.scrollHeight) + "px";
  renderComposer();
}

function startRename() {
  if (!state.meta) return;
  const input = $("title-input");
  input.value = state.meta.title || "";
  $("session-title").classList.add("hidden");
  input.classList.remove("hidden");
  input.focus();
  input.select();
}
async function finishRename(save) {
  const input = $("title-input");
  if (input.classList.contains("hidden")) return;
  input.classList.add("hidden");
  $("session-title").classList.remove("hidden");
  const title = input.value.trim();
  if (!save || !state.meta || !title || title === state.meta.title) return;
  try { state.meta = await api("/api/sessions/" + state.meta.id + "/rename", { title }); renderHeader(); refreshSessions(true); } catch (e) { toast(e.message, { error: true }); }
}

// ------------------------------------------------------------------------------------------ session switch + stream
function newSession() {
  closeSlashMenu();
  closeSideCard();
  if (state.streamAbort) state.streamAbort.abort();
  state.current = null;
  tabStore.set("session", "");
  state.meta = null;
  state.live = false;
  view = freshView(null);
  resetTurnStats();
  $("timeline").replaceChildren();
  $("welcome").classList.remove("hidden");
  $("app").classList.add("welcome-mode");
  renderGreeting();
  hideLive();
  resetInspector();
  renderPlan();
  renderHeader();
  refreshSessions(true);
  $("input").focus();
}

async function openSession(id) {
  closeSlashMenu();
  if (state.current !== id) closeSideCard();
  if (state.streamAbort) state.streamAbort.abort();
  state.current = id;
  state.meta = null;
  tabStore.set("session", id);
  view = freshView(id);
  const opening = view;
  resetTurnStats();
  $("timeline").replaceChildren();
  $("welcome").classList.add("hidden");
  $("app").classList.remove("welcome-mode");
  hideLive();
  resetInspector();
  renderPlan();
  let meta;
  try { meta = await api("/api/sessions/" + id); } catch (e) {
    if (view === opening) toast(e.message, { error: true });
    return;
  }
  if (view !== opening) return;
  state.meta = meta;
  state.live = !!meta.live;
  renderHeader();
  refreshSessions(true);
  refreshFiles();
  if (state.live) pollLive();
  stream(id);
}

function applyEvent(event) {
  if (!view || !event) return;
  if (event.seq) {
    if (event.seq <= view.lastSeq) return;
    view.lastSeq = event.seq;
  }
  try { render(event); } catch (err) { console.error(err, event); }
  if (view && view.followTail) scrollToBottom();
}

async function catchUpEvents(activeView, sid) {
  if (!activeView || view !== activeView || activeView.catchUpBusy) return;
  activeView.catchUpBusy = true;
  try {
    const events = await api("/api/sessions/" + sid + "/events?since=" + activeView.lastSeq);
    if (view !== activeView || !Array.isArray(events)) return;
    for (const event of events) applyEvent(event);
  } catch (e) { /* stream or next poll retries */ }
  finally { activeView.catchUpBusy = false; }
}

async function stream(id) {
  const ctrl = new AbortController();
  state.streamAbort = ctrl;
  let since = 0;
  let generation = null;
  for (let attempt = 0; attempt < 1000 && !ctrl.signal.aborted; attempt++) {
    try {
      if (view && view.sid === id && view.lastSeq > since) since = view.lastSeq;
      const query = new URLSearchParams({ since: String(since) });
      if (generation) query.set("generation", generation);
      const res = await fetch("/api/sessions/" + id + "/stream?" + query,
        { headers: { Authorization: "Bearer " + token }, signal: ctrl.signal });
      if (!res.ok) throw new Error("stream " + res.status);
      generation = res.headers.get("X-Event-Log") || generation;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl);
          buffer = buffer.slice(nl + 1);
          if (ctrl.signal.aborted) return;
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "heartbeat") continue;
          if (event.type === "session_rewound") {
            await openSession(id);
            return;
          }
          if (event.seq && event.seq > since) since = event.seq;
          applyEvent(event);
        }
      }
    } catch (e) {
      if (e.name === "AbortError") return;
      setConn(false);
    }
    await new Promise((r) => setTimeout(r, 1500));
  }
}

function nearBottom() { const w = $("timeline-wrap"); return w.scrollHeight - w.scrollTop - w.clientHeight < 160; }
let programmaticScroll = false;
$("timeline-wrap").addEventListener("scroll", () => {
  if (programmaticScroll) { programmaticScroll = false; return; }
  if (view) view.followTail = nearBottom();  // reading further up: stop pulling the view down
});
function scrollToBottom() {
  const w = $("timeline-wrap");
  if (w.scrollHeight - w.scrollTop - w.clientHeight < 2) return;
  programmaticScroll = true;
  w.scrollTop = w.scrollHeight;
}

function copyText(text, btn) {
  const s = String(text || "");
  const done = () => {
    if (!btn) { toast("Copied"); return; }
    btn.replaceChildren(icon("check"));
    btn.classList.add("copied");
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => { btn.replaceChildren(icon("copy")); btn.classList.remove("copied"); }, 1600);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(s).then(done).catch(() => fallbackCopy(s, done));
  } else {
    fallbackCopy(s, done);
  }
}
function fallbackCopy(text, done) {
  const ta = el("textarea", "", text);
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  try { document.execCommand("copy"); done(); } catch (e) { toast("Copy failed", { error: true }); }
  ta.remove();
}
function iconAction(ic, label, onClick) {
  const b = el("button", "msg-act");
  b.type = "button";
  b.title = label;
  b.setAttribute("aria-label", label);
  b.append(icon(ic));
  b.addEventListener("click", onClick);
  return b;
}

function startEditMessage(wrap, msgEl, footEl, seq, originalText, hasAttachments = false) {
  const originalView = view;
  const sid = state.current;
  if (!sid || state.live) { toast("Stop the chat before editing a message", { error: true }); return; }
  if (wrap.querySelector(".edit-box")) return;
  const box = el("div", "edit-box");
  const ta = el("textarea", "edit-input");
  ta.value = originalText;
  const grow = () => { ta.style.height = "auto"; ta.style.height = Math.min(240, Math.max(44, ta.scrollHeight)) + "px"; };
  ta.addEventListener("input", grow);
  const actions = el("div", "edit-actions");
  const cancel = el("button", "ghost small", "Cancel");
  cancel.type = "button";
  const save = el("button", "primary small", "Send");
  save.type = "button";
  const close = () => { box.remove(); msgEl.classList.remove("hidden"); footEl.classList.remove("hidden"); };
  const submit = async () => {
    const next = ta.value.trim();
    if (!next && !hasAttachments) return;
    if (state.live) { toast("Stop the chat before editing a message", { error: true }); return; }
    save.disabled = true;
    cancel.disabled = true;
    try {
      const mode = currentMode();
      const guarded = await prepareSendGuards(mode, effortFor(mode), {
        checkEffortSwitch: true,
        hasImages: !!hasAttachments,
        locked: true,
      });
      if (!guarded) {
        save.disabled = false;
        cancel.disabled = false;
        return;
      }
      const payload = { seq, text: next, effort: guarded.effort, web_search: !!state.webSearch };
      if (mode === "ultra" && state.requireTeam) payload.require_team = true;
      noteProfileSwitch((await api("/api/sessions/" + sid + "/edit", payload) || {}).profile_switch);
      if (view !== originalView) return;
      state.requireTeam = false;
      await openSession(sid);
      refreshStatus();
    } catch (e) {
      toast(e.message, { error: true });
      save.disabled = false;
      cancel.disabled = false;
    }
  };
  cancel.addEventListener("click", close);
  save.addEventListener("click", submit);
  ta.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { ev.stopPropagation(); close(); }
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) { ev.preventDefault(); submit(); }
  });
  actions.append(cancel, save);
  box.append(ta, actions);
  msgEl.classList.add("hidden");
  footEl.classList.add("hidden");
  wrap.prepend(box);
  grow();
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
}

// ------------------------------------------------------------------------------------------ timeline rendering
function addEntry(node, parent) {
  const box = el("div", "entry");
  box.append(node);
  (parent || $("timeline")).append(box);
  return box;
}
function note(text, kind, parent) {
  const line = el("div", "note-line" + (kind ? " " + kind : ""));
  line.append(el("span", "mark", kind === "warn" ? "!" : kind === "err" ? "✕" : "·"), el("span", "", text));
  addEntry(line, parent);
  return line;
}
const isLead = (agent) => Object.prototype.hasOwnProperty.call(LEAD, agent);
const memberName = (agent) => (view && view.agentToMember.get(agent))
  || (typeof agent === "string" && agent.startsWith("sub_") ? agent.slice(4) : null);

function toolTarget(tool, args) {
  args = args || {};
  if (tool === "spawn_subagents") return "";
  if (tool === "send_back") return (args.items || []).map((i) => persona(i.name)).join(", ");
  if (tool === "load_playbook") return PLAYBOOK_TEXT[args.name] || args.name || "";
  if (args.path) return args.path;
  if (args.url) return String(args.url).replace(/^https?:\/\//, "").slice(0, 80);
  if (args.query) return "“" + args.query + "”";
  if (args.code) return String(args.code).split("\n")[0].slice(0, 80);
  return "";
}

function toolRow(e) {
  const [glyph, verb] = TOOL[e.tool] || ["dot", e.tool];
  const d = el("details", "tool");
  const s = el("summary");
  const g = el("span", "glyph");
  g.append(icon(glyph));
  s.append(g, el("span", "verb", verb));
  const target = toolTarget(e.tool, e.arguments);
  if (target) s.append(el("span", "target", target));
  const res = el("span", "res");
  res.append(el("span", "spin"));
  s.append(res);
  d.append(s);
  d._args = e.arguments || {};
  return d;
}

function finishTool(row, e) {
  const res = row.querySelector(".res");
  res.replaceChildren(el("span", e.ok ? "ok" : "bad", e.ok ? "✓" : "✕"), el("span", "", fmtDur(e.wall_s ?? 0).replace(/^0s$/, "<1s")));
  const out = el("div", "out");
  const args = Object.entries(row._args || {}).filter(([k]) => !["content"].includes(k));
  if (args.length) {
    out.append(el("b", "", "Arguments  "));
    out.append(document.createTextNode(args.map(([k, v]) => k + "=" + (typeof v === "string" ? v : JSON.stringify(v))).join("  ").slice(0, 600) + "\n\n"));
  }
  out.append(el("b", "", e.ok ? "Result  " : "Failed  "));
  out.append(document.createTextNode(String(e.output || "").slice(0, 4000) || "(no output)"));
  row.append(out);
  if (!e.ok) row.querySelector(".verb").classList.add("bad");
}

function leadToolStarted(e) {
  if (e.tool === "update_todo") return;  // the plan card shows it
  if (e.tool === "load_playbook") { note("Playbook: " + (PLAYBOOK_TEXT[(e.arguments || {}).name] || (e.arguments || {}).name || "")); return; }
  const row = toolRow(e);
  addEntry(row);
  view.pending.push({ agent: e.agent, tool: e.tool, id: e.call_id, row });
}
function leadToolFinished(e) {
  const i = view.pending.findIndex((p) => p.agent === e.agent && (e.call_id ? p.id === e.call_id : p.tool === e.tool));
  if (i < 0) return;
  const [p] = view.pending.splice(i, 1);
  finishTool(p.row, e);
  if (["write_file", "edit_file", "run_python", "assemble_files"].includes(e.tool)) refreshFiles();
}

function stripFences(text) {
  return String(text || "").replace(/```[\s\S]*?(```|$)/g, "").trim();
}

// Consecutive thoughts fold into one line ("Thought 3 times · 6s") so the results stay in view.
function thinkingStep(e, n) {
  const step = el("div", "think-step");
  step.append(el("div", "think-meta", "#" + n + " · " + fmtDur(e.wall_s) + " · " + fmtK(e.reasoning_tokens) + " tokens" +
                                         (e.forced_close ? " · hit the limit, asked to wrap up" : "")), el("pre", "", e.reasoning));
  return step;
}
function thinkingSummary(g) {
  return (g.n > 1 ? "Thought " + g.n + " times · " : "Thought for ") + fmtDur(g.secs);
}
function addThinking(e) {
  const tl = $("timeline");
  let g = view.thinkGroup;
  if (!g || tl.lastElementChild !== g.box) {
    const d = el("details", "thinking");
    const s = el("summary");
    const chev = el("span", "chev");
    chev.append(icon("chevron"));
    s.append(chev, el("span", "think-label"), el("span", "think-toks"));
    d.append(s);
    g = view.thinkGroup = { details: d, box: addEntry(d), n: 0, secs: 0, toks: 0 };
  }
  g.n += 1;
  g.secs += e.wall_s || 0;
  g.toks += e.reasoning_tokens || 0;
  g.details.append(thinkingStep(e, g.n));
  g.details.querySelector(".think-label").textContent = thinkingSummary(g);
  g.details.querySelector(".think-toks").textContent = fmtK(g.toks) + " tokens";
}

function render(e) {
  if ((e.type === "member_started" || e.type === "member_report") && e.agent_id) {
    view.agentToMember.set(e.agent_id, e.member);
  }
  if (e.type === "member_started") {  // written by the host, keyed by member
    setMember(e.member, { status: "working", rework: (e.rework || 0) > 0,
                          now: (e.rework ? "Rework #" + e.rework : "Starting") + " · " + (EFFORT_TEXT[e.effort] || e.effort) + " effort" });
    return;
  }
  if (e.type === "member_report") {
    const r = e.report || {};
    const checks = r.host_checks || [];
    const passed = checks.length ? checks.every((c) => c.ok) : r.status === "done";
    setMember(e.member, { status: passed ? "passed" : "failed", waiting: null, report: r,
                          now: (r.summary || "").slice(0, 120) + (r.no_progress ? " (no progress)" : "") });
    if (view.memberShown === e.member) renderMemberDetail(e.member);
    return;
  }
  const name = memberName(e.agent);
  if (name) { memberEvent(name, e); return; }
  switch (e.type) {
    case "user_message": {
      view.hasUser = true;
      view.runStartedAt = e.ts;
      const msgEffort = e.effort && EFFORTS.some(([v]) => v === e.effort) ? e.effort : DEFAULT_EFFORT[currentMode()];
      view.lastEffort = msgEffort;
      if (view.sid && !view.effortUserPicked) {
        state.sessionEfforts[view.sid] = msgEffort;
      }
      const wrap = el("div", "user-wrap");
      const attachments = Array.isArray(e.attachments) ? e.attachments : [];
      if (attachments.length) {
        const strip = el("div", "user-attachments");
        const activeView = view;
        const sid = view.sid || state.current;
        for (const att of attachments) {
          const btn = el("button", "user-attach-btn");
          btn.type = "button";
          btn.title = att.name || att.path || "Image";
          const img = document.createElement("img");
          img.className = "user-attach-img";
          img.alt = att.name || "Attached image";
          btn.append(img);
          const applyUrl = (url) => {
            if (!SAFE_IMAGE_DATA_URL_RE.test(String(url || ""))) return;
            img.src = url;
            btn.onclick = () => openLightbox(url, att.name || att.path);
          };
          const cached = activeView.attachmentCache.get(att.path);
          if (cached) {
            applyUrl(cached);
          } else if (sid && att.path) {
            api("/api/sessions/" + sid + "/attachment?path=" + encodeURIComponent(att.path)).then((res) => {
              if (view !== activeView || !res || !res.data_url) return;
              activeView.attachmentCache.set(att.path, res.data_url);
              applyUrl(res.data_url);
            }).catch(() => {
              btn.replaceChildren(el("span", "user-attach-fallback", att.name || "Image"));
            });
          }
          strip.append(btn);
        }
        wrap.append(strip);
      }
      const msgEl = el("div", "user-msg", e.text);
      const foot = el("div", "user-foot");
      const actions = el("div", "msg-actions");
      const copyBtn = iconAction("copy", "Copy message", () => copyText(e.text, copyBtn));
      actions.append(copyBtn);
      if (e.seq && (!state.status || state.status.actions !== false)) {
        actions.append(iconAction("pencil", "Edit message", () => startEditMessage(wrap, msgEl, foot, e.seq, e.text, attachments.length > 0)));
      }
      foot.append(actions);
      const bits = [];
      if (attachments.length) bits.push(plural(attachments.length, "image"));
      if (e.effort) bits.push((EFFORT_TEXT[e.effort] || e.effort) + " effort");
      if (e.require_team) bits.push("Force parallel");
      if (e.web_search) bits.push("Web");
      if (e.fast) bits.push("Fast");
      if (bits.length) foot.append(el("div", "user-meta", bits.join(" · ")));
      wrap.append(msgEl, foot);
      addEntry(wrap);
      renderComposer();
      break;
    }
    case "history_edited":
      if (e.files_retained) note("Conversation rewound. Existing workspace files were kept.", "warn");
      break;
    case "model_turn":
      trackReread(e);
      if (!isLead(e.agent)) break;
      view.lastLeadTurn = e;
      updateTurnStats(e);
      if (e.reasoning) addThinking(e);
      if (e.tool_calls && e.tool_calls.length) {
        const said = stripFences(e.content);
        if (said && said.length < 1200) { const p = el("div", "answer-body interim"); p.append(MD.render(said)); addEntry(p); }
      }
      break;
    case "todo":
      if (isLead(e.agent)) { view.todo = e.items || []; renderPlan(); }
      break;
    case "tool_started":
      if (isLead(e.agent)) leadToolStarted(e);
      break;
    case "tool_finished":
      if (isLead(e.agent)) leadToolFinished(e);
      break;
    case "format_error":
      note("Malformed tool call; asked the model to resend: " + (e.errors || []).join("; "), "warn");
      break;
    case "dispatch_refused":
      note("Dispatch plan rejected by the host: " + (e.reasons || []).join("; "), "warn");
      break;
    case "dispatch_accepted":
      startWave(e);
      break;
    case "wave_started":
      for (const [member, agent] of Object.entries(e.agent_ids || {})) view.agentToMember.set(agent, member);
      for (const m of e.members || []) setMember(m, { status: "working", rework: e.kind === "send_back" });
      if (e.kind === "send_back") note("Sent back for rework: " + (e.members || []).map(personaLabel).join(", "), "warn");
      break;
    case "wave_finished":
      finishWave(e);
      break;
    case "scheduler":
      if (e.event === "waiting") {
        const reason = waitReason(e.reason);
        view.waiting.set(e.for_agent, reason);
        const m = memberName(e.for_agent);
        if (m) setMember(m, { waiting: reason });
      } else if (e.event === "slot_granted") {
        view.waiting.delete(e.for_agent);
        const m = memberName(e.for_agent);
        if (m) setMember(m, { waiting: null });
      }
      break;
    case "messages_replaced":
      if (view) view.rereadPrev = {};  // a compaction rewrites history on purpose: that re-read is expected
      if (!e.reason || e.reason === "compaction") {
        note("Context got long; earlier turns were compacted into a summary (" + e.before + " → " + e.after + " messages)");
      }
      break;
    case "pause_requested": note("Pause requested: stopping after this step", "warn"); break;
    case "paused": note("Paused", "warn"); break;
    case "resumed": note("Resumed"); break;
    case "stop_requested": note("Stop requested", "warn"); break;
    case "interrupted": note("The last run was interrupted (the app quit). Send a message to continue.", "warn"); break;
    case "answer":
      renderAnswer(e);
      break;
    case "run_finished": {
      const st = e.status;
      const took = view.runStartedAt ? fmtDur(e.ts - view.runStartedAt) : "";
      const div = el("div", "divider " + st);
      const label = el("span", "divider-text");
      if (st === "done") label.append(el("span", "star", "✦"));
      label.append(document.createTextNode((STATUS_TEXT[st] || st) + (took ? " in " + took : "")));
      div.append(label);
      addEntry(div);
      if (e.error) note(friendlyError(e.error), "err");
      view.pending.forEach((p) => p.row.querySelector(".res").replaceChildren(el("span", "", "Aborted")));
      view.pending = [];
      view.waiting.clear();
      for (const m of view.members.values()) if (m.waiting) setMember(m.name, { waiting: null });
      refreshFiles();
      refreshSessions(true);
      break;
    }
    default:
      break;
  }
}

function waitReason(reason) {
  const r = String(reason || "");
  if (/memory gear/.test(r)) return r.replace(/^memory gear: /, "");
  if (/memory reading/.test(r)) return "no fresh memory reading yet";
  if (/slot/.test(r)) return "all model slots busy";
  return r;
}

function renderAnswer(e) {
  const box = el("div", "answer");
  const mark = el("span", "logo small");
  mark.setAttribute("aria-hidden", "true");
  box.append(mark);
  const body = el("div", "answer-body");
  body.append(MD.render(e.text || "(no written answer)"));
  if (Array.isArray(e.acceptance) && e.acceptance.length) {
    const detail = el("details", "web-acceptance");
    const count = e.acceptance.filter((item) => item.ok === true).length;
    const scores = e.review_scores;
    const score = Array.isArray(scores) && scores.length === 3
      ? " · 截图中间分 " + [...scores].sort((a, b) => a - b)[1] + "/5" : "";
    detail.append(el("summary", "", "逐项验收 · " + count + "/" + e.acceptance.length + " 有证据" + score));
    for (const item of e.acceptance) {
      const row = el("div", "lrow" + (item.ok ? " ok" : ""));
      row.append(el("span", "mark", item.ok ? "✓" : "？"));
      row.append(el("span", "txt", item.item + " · " + item.note));
      detail.append(row);
    }
    body.append(detail);
  }
  const foot = [];
  if (e.team && e.team.length) foot.push("Agents: " + e.team.map(personaLabel).join(", "));
  if (e.status && e.status !== "done") foot.push("Status: " + e.status);
  if (e.ledger) {
    const lines = parseLedger(e.ledger);
    const bad = lines.filter((l) => !l.ok).length;
    if (lines.length) foot.push(plural(lines.length, "check") + (bad ? ", " + bad + " failed" : e.acceptance ? " passed (tools)" : ", all passed"));
  }
  if (foot.length) body.append(el("div", "answer-foot", foot.join(" · ")));
  const actions = el("div", "answer-actions");
  const copyBtn = iconAction("copy", "Copy", () => copyText(e.text || "", copyBtn));
  actions.append(copyBtn);
  body.append(actions);
  box.append(body);
  addEntry(box);
  if (e.ledger) { view.ledger = e.ledger; renderLedger(); }
}

function resetTurnStats() {
  for (const id of ["st-context", "st-cache", "st-speed"]) $(id).textContent = "—";
  $("st-context-bar").style.width = "0";
  $("st-context").title = "";
  $("speed-stat").title = "Generation speed after the first token";
  state.speeds = [];
  drawSpark();
}

// Tokens the server read again although it had just produced them (a history that renders differently from the
// model's own output forces this hybrid model back to its last checkpoint). Same rule as src/harness/reread_stats.py.
function trackReread(e) {
  if (!view || !Number.isFinite(e.prompt_tokens) || !Number.isFinite(e.generated_tokens)) return;
  view.rereadPrev = view.rereadPrev || {};
  const key = e.role || e.agent;
  const a = view.rereadPrev[key];
  view.rereadPrev[key] = e;
  if (!a || e.turn !== a.turn + 1 || !Number.isFinite(e.cached_tokens)) return;
  const fresh = Math.max(0, e.prompt_tokens - a.prompt_tokens - a.generated_tokens);
  const waste = (e.prompt_tokens - e.cached_tokens) - fresh;
  if (waste <= 200) return;
  view.reread = view.reread || { turns: 0, tokens: 0 };
  view.reread.turns += 1;
  view.reread.tokens += waste;
}

function updateTurnStats(e) {
  const ctx = state.status && state.status.model ? state.status.model.settings.ctx_size : null;
  if (e.prompt_tokens) {
    if (view) view.lastPromptTokens = e.prompt_tokens;
    $("st-context").textContent = (e.prompt_tokens_estimated ? "~" : "") + fmtK(e.prompt_tokens) + (ctx ? " / " + fmtK(ctx) : "");
    $("st-context").title = e.prompt_tokens_estimated ? "Estimated prompt size; the model did not report usage" : "";
    $("st-context-bar").style.width = ctx ? Math.min(100, 100 * e.prompt_tokens / ctx) + "%" : "0";
  }
  const rr = view && view.reread;
  $("st-cache").textContent = (e.prompt_tokens && Number.isFinite(e.cached_tokens)
    ? Math.round(100 * e.cached_tokens / e.prompt_tokens) + "%" : "—")
    + (rr && rr.tokens ? " · ↻ " + fmtDur(rr.tokens / 420) : "");
  $("st-cache").title = rr && rr.tokens
    ? "This chat re-read " + fmtK(rr.tokens) + " tokens it had just written (" + rr.turns + " turns, about "
      + fmtDur(rr.tokens / 420) + " lost)"
    : "";
  const generated = e.generated_tokens ?? ((e.reasoning_tokens || 0) + (e.content_tokens || 0));
  if (generated && Number.isFinite(e.ttft_s) && e.wall_s >= e.ttft_s) {
    const speed = generated / Math.max(0.1, e.wall_s - e.ttft_s);
    $("st-speed").textContent = speed.toFixed(1) + " tok/s";
    $("speed-stat").title = "First token after " + e.ttft_s.toFixed(1) + " s · Generation " + speed.toFixed(1) + " tok/s";
    state.speeds.push(speed);
    if (state.speeds.length > 16) state.speeds.shift();
    drawSpark();
  } else {
    $("st-speed").textContent = "—";
    $("speed-stat").title = "Generation speed unavailable for this turn";
  }
}
function drawSpark() {
  const vals = state.speeds;
  const line = $("st-spark-line");
  if (vals.length < 2) { line.setAttribute("points", ""); return; }
  const max = Math.max(...vals, 1);
  const step = 44 / (vals.length - 1);
  line.setAttribute("points", vals.map((v, i) => (i * step).toFixed(1) + "," + (12.5 - 11 * v / max).toFixed(1)).join(" "));
}

// ------------------------------------------------------------------------------------------ plan
function renderPlan() {
  const items = view ? view.todo : [];
  const box = $("plan");
  box.classList.toggle("hidden", !items.length);
  const list = $("plan-items");
  list.replaceChildren();
  let done = 0;
  for (const item of items) {
    if (item.status === "done") done += 1;
    const li = el("li", item.status);
    li.append(el("span", "box", item.status === "done" ? "✓" : ""), el("span", "", item.text));
    list.append(li);
  }
  const all = items.length && done === items.length;
  $("plan-progress").textContent = items.length ? done + " / " + items.length + (all ? " · all done" : "") : "";
  $("plan-progress").classList.toggle("all", !!all);
  if (view && view.planAuto !== all) { $("plan").classList.toggle("collapsed", !!all); view.planAuto = all; }
}

// ------------------------------------------------------------------------------------------ Ultra agents
function startWave(e) {
  const names = (e.members || []).map((m) => m.name);
  seatWave(names);
  const wave = el("div", "wave");
  const head = el("div", "wave-head");
  const ic = el("span", "glyph");
  ic.append(icon("users"));
  head.append(ic, el("b", "", plural(names.length, "agent") + " in parallel"),
              el("span", "", e.subtitle ?? "each edits only the files it owns"));
  const grid = el("div", "members");
  wave.append(head, grid);
  addEntry(wave);
  view.currentWave = { node: wave, grid, foot: null };
  for (const m of e.members || []) {
    const card = el("button", "member idle seat-" + seatOf(m.name));
    card.type = "button";
    const mh = el("div", "mh");
    mh.append(personaTag(m.name), el("span", "ms", "Standby"));
    card.append(mh, el("div", "owns", m.name + " · " + (m.owns || []).join("  ")),
                el("div", "now", (EFFORT_TEXT[m.effort] || m.effort) + " effort"), el("div", "bar"));
    card.querySelector(".bar").append(el("span"));
    card.addEventListener("click", () => showMember(m.name));
    grid.append(card);
    const old = view.members.get(m.name);
    view.members.set(m.name, Object.assign(old || {}, { name: m.name, effort: m.effort, owns: m.owns || [], card, status: "idle" }));
  }
  renderTeamTab();
}

const MEMBER_TEXT = (m) => (m.status === "working" && m.waiting)
  ? "Queued"
  : ({ working: m.rework ? "Reworking" : "Working", passed: "✓ Passed", failed: "✕ Failed", idle: "Standby" }[m.status] || m.status);
function setMember(name, patch) {
  const m = view.members.get(name) || { name, owns: [] };
  Object.assign(m, patch);
  view.members.set(name, m);
  if (m.card) {
    const ms = m.card.querySelector(".ms");
    ms.textContent = MEMBER_TEXT(m);
    ms.className = "ms " + (m.status === "working" && m.waiting ? "queued" : m.status);
    ms.title = (m.status === "working" && m.waiting) ? m.waiting : "";
    m.card.className = "member seat-" + seatOf(name) + " " + (m.status === "working" ? "working" : m.status === "idle" ? "idle" : "done");
    if (patch.now) m.card.querySelector(".now").textContent = patch.now;
  }
  renderTeamTab();
  if ("status" in patch) syncUltra();
}

function memberEvent(name, e) {
  if (!view.memberEvents.has(name)) view.memberEvents.set(name, []);
  view.memberEvents.get(name).push(e);
  if (e.type === "tool_started") {
    const [, verb] = TOOL[e.tool] || ["", e.tool];
    setMember(name, { now: verb + " " + toolTarget(e.tool, e.arguments) });
  } else if (e.type === "tool_finished" && ["write_file", "edit_file", "assemble_files"].includes(e.tool)) {
    refreshFiles();
  }
  if (view.memberShown === name) renderMemberDetail(name);
}

function finishWave(e) {
  const wave = view.currentWave;
  if (!wave) return;
  const checks = e.team_checks || [];
  const text = e.summary
    ? ((e.all_passed ? "✓ " : "✕ ") + e.summary)
    : (e.all_passed ? "✓ Host re-check: all passed" : "✕ Host re-check: some checks failed");
  const foot = el("div", "wave-foot " + (e.all_passed ? "ok" : "bad"), text + (checks.length ? " (" + checks.map((c) => c.tool + " " + c.path + (c.ok ? " ✓" : " ✕")).join(", ") + ")" : ""));
  wave.node.append(foot);
}

function renderTeamTab() {
  const box = $("team");
  const tab = document.querySelector('.tabs button[data-tab="team"]');
  tab.replaceChildren(document.createTextNode("Agents"));
  if (view && view.members.size) tab.append(el("span", "count", String(view.members.size)));
  box.replaceChildren();
  if (!view || !view.members.size) { box.append(el("p", "empty", "No agents dispatched in this chat")); return; }
  for (const m of view.members.values()) {
    const card = el("button", "member seat-" + seatOf(m.name) + " " + (m.status === "working" ? "working" : m.status === "idle" ? "idle" : "done"));
    card.type = "button";
    const mh = el("div", "mh");
    const badge = el("span", "ms " + (m.status === "working" && m.waiting ? "queued" : m.status), MEMBER_TEXT(m));
    if (m.status === "working" && m.waiting) badge.title = m.waiting;
    mh.append(personaTag(m.name), badge);
    card.append(mh, el("div", "owns", m.name + " · " + (m.owns || []).join("  ")));
    if (m.report && m.report.summary) card.append(el("div", "now", m.report.summary));
    card.addEventListener("click", () => showMember(m.name));
    box.append(card);
  }
}

function showMember(name) {
  view.memberShown = name;
  switchTab("team");
  renderMemberDetail(name);
}

function renderMemberDetail(name) {
  const box = $("member-detail");
  let detail = view.memberDetail;
  if (!detail || detail.name !== name) {
    const h = el("h4");
    h.append(personaTag(name), document.createTextNode(" · " + name));
    detail = view.memberDetail = { name, entries: el("div"), report: el("div"), rendered: 0, pending: [] };
    box.replaceChildren(h, detail.entries, detail.report);
    box.scrollTop = 0;
  }
  box.classList.remove("hidden");
  const events = view.memberEvents.get(name) || [];
  for (const e of events.slice(detail.rendered)) {
    if (e.type === "model_turn" && e.reasoning) {
      const d = el("details", "thinking");
      const s = el("summary");
      const chev = el("span", "chev");
      chev.append(icon("chevron"));
      s.append(chev, el("span", "think-label", "Thought for " + fmtDur(e.wall_s)), el("span", "think-toks", fmtK(e.reasoning_tokens) + " tokens"));
      d.append(s, el("pre", "", e.reasoning));
      detail.entries.append(d);
    } else if (e.type === "tool_started") {
      const row = toolRow(e);
      detail.entries.append(row);
      detail.pending.push({ tool: e.tool, id: e.call_id, row });
    } else if (e.type === "tool_finished") {
      const i = detail.pending.findIndex((p) => e.call_id ? p.id === e.call_id : p.tool === e.tool);
      if (i >= 0) finishTool(detail.pending.splice(i, 1)[0].row, e);
    } else if (e.type === "format_error") {
      const n = el("div", "note-line warn");
      n.append(el("span", "mark", "!"), el("span", "", "Malformed call, resent: " + (e.errors || []).join("; ")));
      detail.entries.append(n);
    }
  }
  detail.rendered = events.length;
  const m = view.members.get(name);
  if (m && m.report && detail.latestReport !== m.report) {
    const r = detail.latestReport = m.report;
    const n = el("div", "note-line");
    n.append(el("span", "mark", "→"), el("span", "", "Submitted: " + (r.status || "") + " · " + (r.summary || "")));
    detail.report.replaceChildren(n);
    for (const c of r.host_checks || []) {
      const line = el("div", "lrow " + (c.ok ? "ok" : "bad"));
      line.append(el("span", "mark", c.ok ? "✓" : "✕"), el("span", "txt", "Host re-check " + c.tool + " " + c.path + (c.detail ? ": " + c.detail : "")));
      detail.report.append(line);
    }
  }
}

// ------------------------------------------------------------------------------------------ live line
let liveTimer = null;
function hideLive() {
  $("live").classList.add("hidden");
  $("live").replaceChildren();
  if (view && view.liveRows) view.liveRows.clear();
  if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
}
async function pollLive() {
  if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
  const activeView = view;
  const sid = state.current;
  if (!sid || !state.live) { hideLive(); return; }
  if (activeView.livePending) return;
  activeView.livePending = true;
  try {
    const data = await api("/api/sessions/" + sid + "/live");
    if (view !== activeView || !state.live) return;
    if (data.seq && data.seq > activeView.lastSeq) {
      await catchUpEvents(activeView, sid);
      if (view !== activeView) return;
    }
    if (!data.live) {
      await catchUpEvents(activeView, sid);
      if (view !== activeView) return;
      state.live = false;
      renderHeader();
      hideLive();
      return;
    }
    renderLive(data);
  } catch (e) { /* the session poll shows connection problems */ }
  finally { activeView.livePending = false; }
  if (view === activeView && state.live) liveTimer = setTimeout(pollLive, 250);
}

function phaseText(a) {
  const loading = state.status && state.status.model && state.status.model.state === "starting";
  if (a.phase === "reading" && loading) return "waiting for the model to load (LM Studio hands it over first)";
  if (a.phase === "reading") return a.prompt_estimate > 4000 ? "reading (~" + fmtK(a.prompt_estimate) + " tokens)" : "reading";
  if (a.phase === "thinking") return "thinking";
  if (a.phase === "writing") return "writing";
  if (a.phase === "calling") return "calling a tool";
  return "working";
}

function liveStreamText(a) {
  const r = (a.reasoning_text || a.reasoning_tail || "").trim();
  const c = (a.content_text || a.content_tail || "").trim();
  if (a.phase === "writing" && c) return r ? r + "\n\n— Writing —\n" + c : c;
  return r || c;
}

function livePreviewText(a) {
  const src = (a.phase === "writing" && a.content_tail) ? a.content_tail : (a.reasoning_tail || a.content_tail || "");
  return src.slice(-280);
}

function ensureLiveRow(agent, member) {
  let entry = view.liveRows.get(agent);
  if (entry) return entry;
  const row = el("div", "live-row" + (member ? " member-row seat-" + seatOf(member) : ""));
  const text = el("div", "live-text");
  const head = el("button", "live-head");
  head.type = "button";
  head.setAttribute("aria-expanded", "false");
  const chev = el("span", "chev hidden");
  chev.append(icon("chevron"));
  const who = el("span", "who");
  const meta = el("span", "meta");
  head.append(chev, who, meta);
  const tail = el("div", "live-tail hidden");
  tail.title = "Click to watch live thinking";
  const stream = el("pre", "live-stream hidden");
  entry = { row, head, chev, who, meta, tail, stream, member, full: "", preview: "" };
  const toggle = () => {
    if (!row.classList.contains("has-stream")) return;
    if (view.liveOpen.has(agent)) view.liveOpen.delete(agent);
    else view.liveOpen.add(agent);
    const open = view.liveOpen.has(agent);
    row.classList.toggle("open", open);
    head.setAttribute("aria-expanded", String(open));
    if (open) {
      if (stream.textContent !== entry.full) stream.textContent = entry.full;
      stream.classList.remove("hidden");
      tail.classList.add("hidden");
      stream.scrollTop = stream.scrollHeight;
    } else {
      stream.classList.add("hidden");
      tail.textContent = entry.member ? "" : entry.preview;
      tail.classList.toggle("hidden", !!entry.member || !entry.preview);
    }
  };
  head.addEventListener("click", toggle);
  tail.addEventListener("click", () => { if (!tail.classList.contains("writing")) toggle(); });
  text.append(head, tail, stream);
  row.append(el("span", "pulse"), text);
  view.liveRows.set(agent, entry);
  return entry;
}

function renderLive(data) {
  const box = $("live");
  const agents = Object.entries(data.agents || {}).filter(([, a]) => a.active);
  agents.sort(([a], [b]) => (isLead(b) ? 1 : 0) - (isLead(a) ? 1 : 0));
  const activeKeys = new Set(agents.map(([agent]) => agent));
  for (const [key, entry] of Array.from(view.liveRows.entries())) {
    if (!activeKeys.has(key)) {
      entry.row.remove();
      view.liveRows.delete(key);
    }
  }
  const idleRow = box.querySelector(".live-row.idle-fallback");
  if (!agents.length) {
    if (!idleRow) {
      const row = el("div", "live-row idle-fallback");
      const text = el("div", "live-text");
      const head = el("div", "live-head");
      head.append(el("span", "who"), el("span", "meta", "a tool is running or queued"));
      text.append(head);
      row.append(el("span", "pulse"), text);
      box.append(row);
    }
    const who = box.querySelector(".live-row.idle-fallback .who");
    if (who) who.textContent = state.meta && state.status && state.status.model && state.status.model.state === "starting" ? "Loading the model" : "Working";
  } else if (idleRow) {
    idleRow.remove();
  }
  agents.forEach(([agent, a], idx) => {
    const member = memberName(agent);
    const wait = view && view.waiting.get(agent);
    const entry = ensureLiveRow(agent, member);
    entry.member = member;
    if (member) entry.row.className = "live-row member-row seat-" + seatOf(member) +
      (entry.row.classList.contains("has-stream") ? " has-stream" : "") +
      (entry.row.classList.contains("open") ? " open" : "");
    entry.who.textContent = (member ? persona(member) : LEAD[agent] || agent) + " · " + (wait ? "queued" : phaseText(a));
    const bits = wait ? [wait, fmtDur(a.elapsed_s)] : [fmtDur(a.elapsed_s)];
    const produced = (a.reasoning_tokens || 0) + (a.content_tokens || 0) + (a.tool_tokens || 0);
    if (!wait && produced) bits.push(fmtK(produced) + " tokens");
    if (!wait && a.tok_s) bits.push(a.tok_s + " tok/s");
    entry.meta.textContent = bits.join(" · ");

    const full = wait ? "" : liveStreamText(a);
    const liveWriting = !wait && !member && a.phase === "writing" && (a.content_text || a.content_tail || "").trim();
    const preview = liveWriting || (full && !member ? livePreviewText(a) : "");
    entry.full = full;
    entry.preview = preview;
    const hasStream = !!full;
    const open = hasStream && view.liveOpen.has(agent);
    entry.row.classList.toggle("has-stream", hasStream);
    entry.row.classList.toggle("open", open);
    entry.chev.classList.toggle("hidden", !hasStream);
    entry.head.setAttribute("aria-expanded", String(open));
    entry.head.title = hasStream ? (open ? "Click to collapse live thinking" : "Click to watch live thinking") : "";

    if (open) {
      entry.tail.classList.add("hidden");
      entry.tail.classList.remove("writing");
      const wasHidden = entry.stream.classList.contains("hidden");
      const atBottom = wasHidden || (entry.stream.scrollHeight - entry.stream.scrollTop - entry.stream.clientHeight < 36);
      entry.stream.classList.remove("hidden");
      if (entry.stream.textContent !== full) {
        entry.stream.textContent = full;
        if (atBottom) entry.stream.scrollTop = entry.stream.scrollHeight;
      }
    } else {
      entry.stream.classList.add("hidden");
      entry.tail.classList.toggle("writing", !!liveWriting);
      if (entry.tail.textContent !== preview) entry.tail.textContent = preview;
      entry.tail.classList.toggle("hidden", !preview);
    }

    if (box.children[idx] !== entry.row) box.insertBefore(entry.row, box.children[idx] || null);
    if (member && view.members.has(member)) setMember(member, { liveTokens: produced });
  });
  box.classList.remove("hidden");
  if (view && view.followTail) scrollToBottom();
}

// ------------------------------------------------------------------------------------------ inspector
const narrow = () => window.matchMedia("(max-width: 1100px)").matches;
function switchTab(tab) {
  state.inspectorTab = tab;
  document.querySelectorAll(".tabs button[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".tab-body").forEach((b) => b.classList.toggle("hidden", b.dataset.body !== tab));
  $("app").classList.remove("no-inspector");
  if (narrow()) $("app").classList.add("show-inspector");
}
function closeInspector() { $("app").classList.remove("show-inspector"); }

function resetInspector() {
  $("file-list").replaceChildren(el("p", "empty", "No files yet"));
  $("file-viewer").classList.add("hidden");
  $("ledger").replaceChildren(el("p", "empty", "No checks yet"));
  $("member-detail").classList.add("hidden");
  $("member-detail").replaceChildren();
  $("preview").removeAttribute("src");
  $("preview-name").textContent = "Pick a web page to preview";
  renderTeamTab();
  document.querySelector('.tabs button[data-tab="ledger"]').replaceChildren(document.createTextNode("Checks"));
  document.querySelector('.tabs button[data-tab="files"]').replaceChildren(document.createTextNode("Files"));
}

function fileIcon(path) {
  if (/\.(html?|svg)$/i.test(path)) return "globe";
  if (/\.(png|jpe?g|webp|gif)$/i.test(path)) return "image";
  if (/\.(py|js|ts|css|json|sh)$/i.test(path)) return "code";
  if (/\.(md|txt)$/i.test(path)) return "text";
  return "file";
}

async function refreshFiles() {
  const activeView = view;
  if (!state.current || activeView.filesBusy) return;
  activeView.filesBusy = true;
  const sid = state.current;
  try {
    const files = await api("/api/sessions/" + sid + "/files");
    if (view !== activeView) return;
    const list = $("file-list");
    list.replaceChildren();
    if (!files.length) list.append(el("p", "empty", "No files yet"));
    const tab = document.querySelector('.tabs button[data-tab="files"]');
    tab.replaceChildren(document.createTextNode("Files"));
    if (files.length) tab.append(el("span", "count", String(files.length)));
    for (const f of files) {
      const prev = view.files.get(f.path);
      const fresh = prev !== undefined && prev !== f.bytes;
      view.files.set(f.path, f.bytes);
      const row = el("button", "frow" + (view.selectedFile === f.path ? " active" : "") + (fresh ? " fresh" : ""));
      row.type = "button";
      const fi = el("span", "fi");
      fi.append(icon(fileIcon(f.path)));
      row.append(fi, el("span", "fp", f.path), el("span", "fs", f.bytes >= 1024 ? (f.bytes / 1024).toFixed(1) + " KB" : f.bytes + " B"));
      row.addEventListener("click", () => openFile(f.path));
      list.append(row);
    }
    if (view.selectedFile && files.some((f) => f.path === view.selectedFile)) openFile(view.selectedFile, true);
  } catch (e) { /* ignore: next refresh */ } finally { activeView.filesBusy = false; }
}

async function openFile(path, quiet) {
  const activeView = view;
  const sid = state.current;
  if (path.startsWith("_attachments/") && /\.(png|jpe?g|webp|gif)$/i.test(path)) {
    if (quiet) return;
    try {
      const cached = activeView.attachmentCache.get(path);
      if (cached) { openLightbox(cached, path.split("/").pop()); return; }
      const res = await api("/api/sessions/" + sid + "/attachment?path=" + encodeURIComponent(path));
      if (view === activeView && res && res.data_url) {
        activeView.attachmentCache.set(path, res.data_url);
        openLightbox(res.data_url, path.split("/").pop());
      }
    } catch (e) { if (view === activeView) toast(e.message, { error: true }); }
    return;
  }
  const request = ++activeView.fileRequest;
  activeView.selectedFile = path;
  if (!quiet) switchTab("files");
  try {
    const data = await api("/api/sessions/" + sid + "/file?path=" + encodeURIComponent(path));
    if (view !== activeView || request !== view.fileRequest || path !== view.selectedFile) return;
    const fileName = $("file-name");
    const code = $("file-code");
    const viewer = $("file-viewer");
    const sameFile = !viewer.classList.contains("hidden") && fileName.textContent === path;
    if (sameFile && code._text === data.text) return;
    const top = sameFile ? code.scrollTop : 0;
    const left = sameFile ? code.scrollLeft : 0;
    fileName.textContent = path;
    viewer.classList.remove("hidden");
    $("file-preview").classList.toggle("hidden", !/\.(html?|svg)$/i.test(path));
    const lines = String(data.text).split("\n");
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    const nodes = document.createDocumentFragment();
    for (const line of lines.slice(0, 5000)) nodes.append(el("span", "ln", line || " "));
    code.replaceChildren(nodes);
    code._text = data.text;
    code.scrollTop = top;
    code.scrollLeft = left;
    document.querySelectorAll(".frow").forEach((r) => r.classList.toggle("active", r.querySelector(".fp").textContent === path));
  } catch (e) { if (!quiet && view === activeView) toast(e.message, { error: true }); }
}

async function previewFile(path) {
  if (!state.current) return;
  try {
    const data = await api("/api/sessions/" + state.current + "/preview", { path });
    view.previewPath = path;
    view.previewUrl = data.url;
    $("preview").src = data.url;
    $("preview-name").textContent = path;
    switchTab("preview");
  } catch (e) { toast(e.message, { error: true }); }
}

function parseLedger(text) {
  return String(text || "").split("\n").filter((l) => /^\s*-\s/.test(l)).map((l) => {
    const t = l.replace(/^\s*-\s*/, "");
    const ok = !/FAILED|\bfailed\b|: error|\bnot ok\b/i.test(t);
    return { text: t.replace(/\s*\[team check\]\s*/, ""), ok, team: /\[team check\]/.test(t) };
  });
}

function renderLedger() {
  const box = $("ledger");
  box.replaceChildren();
  const lines = parseLedger(view.ledger);
  const tab = document.querySelector('.tabs button[data-tab="ledger"]');
  tab.replaceChildren(document.createTextNode("Checks"));
  if (lines.length) tab.append(el("span", "count", String(lines.length)));
  if (!lines.length) { box.append(el("p", "empty", view.ledger ? "No tools ran in this turn" : "No checks yet")); return; }
  for (const l of lines) {
    const row = el("div", "lrow " + (l.ok ? "ok" : "bad"));
    row.append(el("span", "mark", l.ok ? "✓" : "✕"));
    if (l.team) row.append(el("span", "team-tag", "Parallel re-check"));
    row.append(el("span", "txt", l.text));
    box.append(row);
  }
}

// ------------------------------------------------------------------------------------------ status bar
function setConn(ok) {
  const c = $("st-conn");
  c.textContent = ok ? "Local · connected" : "Connection lost, retrying…";
  c.classList.toggle("bad", !ok);
}

async function refreshStatus() {
  let s;
  try { s = await api("/api/status"); } catch (e) { setConn(false); return; }
  setConn(true);
  state.status = s;
  const mem = s.memory && s.memory.free_pct;
  const memEl = $("st-memory");
  memEl.textContent = mem === undefined || mem === null ? "—" : mem + "% free";
  const lowMemory = Number.isFinite(mem);
  memEl.className = lowMemory && mem < 10 ? "bad" : ((lowMemory && mem < 13) || s.slots?.gear > 0 ? "warn" : "");
  if (s.slots) {
    const gear = s.slots.gear;
    const gearText = gear === null || gear === undefined ? "" : ["", " · capped at 2", " · capped at 1", " · no new jobs"][gear] || "";
    $("st-slots").textContent = s.slots.busy + " / " + s.slots.total + (s.slots.waiting ? " · " + s.slots.waiting + " queued" : "") + gearText;
  }
  renderModel(s.model, s.actions);
  renderComposer();
}

function formatAccelLabel(specType, nMax) {
  const raw = String(specType || "").trim().toLowerCase();
  if (!raw || raw === "none") return "plain";
  const parts = raw.split(",").map((p) => p.trim()).filter(Boolean).map((p) => {
    if (p === "draft-dflash2") return "DFlash2";
    if (p === "draft-dflash") return "DFlash";
    if (p === "draft-mtp") return "MTP";
    if (p === "ngram-mod") return "ngram";
    return p;
  });
  let label = parts.join("+");
  if (nMax !== null && nMax !== undefined && Number(nMax) > 0 && raw.includes("draft-")) {
    label += " n=" + Number(nMax);
  }
  return label;
}

const PROFILE_TEXT = {
  balanced: ["Balanced", "5 slots, 196K: Ultra, Max and long chats"],
  turbo: ["⚡ Turbo", "2 slots, 131K: fastest for solo code and math"],
  vision: ["👁 Vision", "2 slots, 64K: reads pasted images"],
};

function noteProfileSwitch(sw) {
  if (!sw || !PROFILE_TEXT[sw.to]) return;
  toast("Switched to " + PROFILE_TEXT[sw.to][0] + " (" + sw.reason + "), ~2–3s reload");
  refreshStatus();
}

function renderModel(model, actions) {
  const dot = $("model-dot");
  const label = $("model-label");
  const profileBtn = $("model-profile");
  const action = $("model-action");
  const idleBtn = $("model-idle");
  if (!actions) {
    dot.className = "dot";
    label.textContent = "Read-only view";
    if (profileBtn) profileBtn.classList.add("hidden");
    action.textContent = "";
    if (idleBtn) idleBtn.classList.add("hidden");
    $("composer").classList.add("hidden");
    return;
  }
  if (!model) return;
  const name = model.settings.label;
  const autoReleased = model.state === "offline" && String(model.detail || "").includes("auto-released");
  dot.className = "dot " + model.state;
  const map = {
    offline: [name + (autoReleased ? " · released while idle" : " · not loaded"), "Load"],
    starting: [name + " · loading…", ""],
    ready: [name + " · ready" + (model.up_s ? " · up " + fmtDur(model.up_s) : ""), model.kind === "demo" ? "" : "Release"],
    stopping: [name + " · releasing…", ""],
    error: [name + " · failed to load", "Retry"],
    safety_stopped: [name + " · stopped by the memory guard", "Load again"],
  };
  const [text, act] = map[model.state] || [model.state, ""];
  label.textContent = text;
  label.title = model.detail || "";
  if (profileBtn) {
    const showProfile = model.kind !== "demo";
    profileBtn.classList.toggle("hidden", !showProfile);
    if (showProfile) {
      const cfg = model.settings || {};
      const prof = cfg.profile || "balanced";
      const isTurbo = prof === "turbo";
      const isVision = prof === "vision";
      const warm = model.state === "ready" && Boolean(model.warmup_done);
      const [pname, pdesc] = PROFILE_TEXT[prof] || [prof, ""];
      const base = "Auto · " + pname;
      profileBtn.textContent = model.state === "starting" && /switching/.test(String(model.detail || ""))
        ? "Auto · switching…" : (warm ? base + " · warm" : base);
      profileBtn.classList.toggle("turbo", isTurbo);
      profileBtn.classList.toggle("vision", isVision);
      profileBtn.classList.toggle("warm", !isTurbo && !isVision && warm);
      profileBtn.disabled = true;  // read-only: the engine follows each message (images, Ultra/Max, solo work)
      const accel = formatAccelLabel(cfg.spec_type, cfg.spec_draft_n_max);
      profileBtn.title = pname + " (" + pdesc + ", " + accel + "). Picked automatically for each message: images go "
        + "to Vision, Ultra and Max to Balanced, new solo work to Turbo; chats stay put so nothing is re-read.";
      profileBtn.onclick = null;
    }
  }
  action.textContent = act;
  action.classList.toggle("hidden", !act);
  action.onclick = act === "Release" ? releaseModel : () => startModel();
  if (idleBtn) {
    const showIdle = model.kind !== "demo";
    idleBtn.classList.toggle("hidden", !showIdle);
    if (showIdle) {
      const minsCfg = Number(model.idle_unload_minutes || 0);
      if (minsCfg > 0) {
        if (model.state === "ready" && model.idle_remaining_s !== null && model.idle_remaining_s !== undefined) {
          const rem = Number(model.idle_remaining_s);
          idleBtn.textContent = "Auto-release in " + (rem < 60 ? "<1" : Math.ceil(rem / 60)) + " min";
        } else {
          idleBtn.textContent = "Auto-release after " + minsCfg + " min";
        }
      } else {
        idleBtn.textContent = "Auto-release off";
      }
      idleBtn.onclick = (e) => { e.stopPropagation(); showIdleMenu(idleBtn, minsCfg); };
    }
  }
  const w = $("welcome-model");
  if (model.kind === "demo") w.textContent = "Demo mode: the model's words are scripted, but file writes, tests and host checks are real.";
  else if (model.state === "ready") w.textContent = state.webSearch
    ? "The model is ready. Runs locally on this Mac, with automatic web search."
    : "The model is ready. Everything runs on this Mac, offline.";
  else if (model.state === "safety_stopped") w.textContent = "The memory guard just stopped the model. Load it again from the status bar once memory frees up.";
  else if (autoReleased) w.textContent = "The model was released while idle to free memory. It reloads when you send a message.";
  else w.textContent = "The model loads with your first message (LM Studio hands it over and gets it back afterwards).";
}

function showIdleMenu(anchor, currentMins) {
  closeMenus();
  const menu = el("div", "menu");
  const choices = [[10, "Release after 10 min idle"], [15, "Release after 15 min idle"], [30, "Release after 30 min idle"], [60, "Release after 60 min idle"], [0, "Never auto-release"]];
  for (const [val, text] of choices) {
    const b = el("button", "", (currentMins === val ? "✓ " : "  ") + text);
    b.type = "button";
    b.addEventListener("click", async () => {
      closeMenus();
      try {
        await api("/api/model/settings", { idle_unload_minutes: val });
        refreshStatus();
        toast(val > 0 ? "The model will be released after " + val + " idle minutes" : "Auto-release is off");
      } catch (e) { toast(e.message, { error: true }); }
    });
    menu.append(b);
  }
  const rect = anchor.getBoundingClientRect();
  menu.style.left = rect.left + "px";
  menu.style.bottom = (window.innerHeight - rect.top + 6) + "px";
  document.body.append(menu);
  state.menuOpen = true;
}

async function startModel() {
  try { await api("/api/model/start", {}); toast("Loading the model…"); refreshStatus(); } catch (e) { toast(e.message, { error: true }); }
}
async function releaseModel() {
  const live = state.sessions.filter((r) => r.live).length;
  const sideBusy = state.status?.btw_busy;
  let force = false;
  if (live || sideBusy) {
    const working = live ? plural(live, "chat") + " still running." : "A side question is still running.";
    force = await confirmDialog("Release the model?", working + " Releasing stops active work first, then hands the model back to LM Studio.", "Stop and release");
    if (!force) return;
  }
  try { await api("/api/model/release", { force }); toast("Releasing the model. LM Studio gets it back automatically."); refreshStatus(); } catch (e) { toast(e.message, { error: true }); }
}

// ------------------------------------------------------------------------------------------ welcome + holiday touches
function renderGreeting() {
  const h = new Date().getHours();
  $("greeting").textContent = h < 5 ? "Working late?" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

// From 1 December to 6 January the welcome page wears a string of warm lights, a little snow and a countdown,
// the printer’s mark gets a sprig, and a finished turn earns a gold star. One click in the status bar turns it all off.
const holiday = { scene: false, timer: null };
function holidaySeason(now) {
  const m = now.getMonth(), d = now.getDate();
  return (m === 11) || (m === 0 && d <= 6);
}
function holidayOn() { return holidaySeason(new Date()) && store.get("holiday") !== "off"; }

function buildHolidayScene() {
  if (holiday.scene) return;
  holiday.scene = true;
  const scene = $("holiday-scene");
  const lights = el("div", "lights");
  const wire = document.createElementNS(SVG_NS, "svg");
  wire.setAttribute("class", "wire");
  wire.setAttribute("viewBox", "0 0 100 20");
  wire.setAttribute("preserveAspectRatio", "none");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", "M0 2 Q 25 18 50 9 T 100 3");
  wire.append(path);
  lights.append(wire);
  const N = 13;
  for (let i = 0; i < N; i++) {  // bulbs follow the same two curves as the wire
    const t = i / (N - 1);
    const y = t <= 0.5 ? quad(2, 18, 9, t * 2) : quad(9, 0, 3, (t - 0.5) * 2);
    const bulb = el("span", "bulb b" + (i % 5));
    bulb.style.left = (t * 100) + "%";
    bulb.style.top = (y * 5) + "%";
    bulb.style.setProperty("--d", ((i * 0.37) % 2.4).toFixed(2) + "s");
    lights.append(bulb);
  }
  const snow = el("div", "snow");
  for (let i = 0; i < 22; i++) {
    const f = el("span", "flake");
    f.style.left = ((i * 47) % 100) + "%";
    f.style.setProperty("--s", (2 + (i * 7) % 4) + "px");
    f.style.setProperty("--t", (9 + (i * 5) % 8) + "s");
    f.style.setProperty("--d", (-(i * 1.3) % 12).toFixed(1) + "s");
    f.style.setProperty("--x", (((i * 13) % 30) - 15) + "px");
    snow.append(f);
  }
  scene.append(snow, lights);
}
function quad(a, ctrl, b, t) { return (1 - t) * (1 - t) * a + 2 * (1 - t) * t * ctrl + t * t * b; }

function pad2(n) { return String(n).padStart(2, "0"); }
function renderCountdown() {
  const box = $("holiday-countdown");
  box.replaceChildren();
  const now = new Date();
  const y = now.getMonth() === 0 ? now.getFullYear() - 1 : now.getFullYear();
  const xmas = new Date(y, 11, 25);
  const newYear = new Date(y + 1, 0, 1);
  const unit = (n, u) => { const s = el("span", "cd-unit"); s.append(el("b", "", n), el("i", "", u)); return s; };
  let label;
  let target = null;
  if (now < xmas) { label = "UNTIL CHRISTMAS"; target = xmas; }
  else if (now.getMonth() === 11 && now.getDate() === 25) label = "MERRY CHRISTMAS";
  else if (now < newYear) { label = "UNTIL THE NEW YEAR"; target = newYear; }
  else label = "HAPPY NEW YEAR";
  box.append(el("span", "cd-label", label));
  if (target) {
    const mins = Math.max(0, Math.floor((target - now) / 60000));
    box.append(unit(String(Math.floor(mins / 1440)), "d"), unit(pad2(Math.floor(mins / 60) % 24), "h"), unit(pad2(mins % 60), "m"));
  }
}

function applyHoliday() {
  const season = holidaySeason(new Date());
  const on = holidayOn();
  document.documentElement.classList.toggle("holiday", on);
  const toggle = $("holiday-toggle");
  toggle.classList.toggle("hidden", !season);
  toggle.replaceChildren(icon("snow"), document.createTextNode(on ? "Holiday lights" : "Holiday lights off"));
  toggle.setAttribute("aria-pressed", String(on));
  $("holiday-scene").classList.toggle("hidden", !on);
  $("holiday-label").classList.toggle("hidden", !on);
  $("holiday-countdown").classList.toggle("hidden", !on);
  if (holiday.timer) { clearInterval(holiday.timer); holiday.timer = null; }
  if (!on) return;
  $("holiday-label").textContent = "Holiday edition";
  buildHolidayScene();
  renderCountdown();
  holiday.timer = setInterval(renderCountdown, 30000);
}

// ------------------------------------------------------------------------------------------ wiring
function welcome() {
  const box = $("suggestions");
  box.replaceChildren();
  for (const [mode, text] of SUGGESTIONS) {
    const b = el("button", "sug sug-" + mode);
    b.type = "button";
    b.append(el("span", "sug-tag", MODE_TEXT[mode]), el("span", "sug-text", text));
    b.addEventListener("click", () => {
      const wasUltra = currentMode() === "ultra";
      state.composerMode = mode;
      $("input").value = text;
      autoGrow();
      renderHeader();
      $("input").focus();
      if (mode === "ultra" && !wasUltra && currentMode() === "ultra") ultraFx.ignite();
    });
    box.append(b);
  }
  renderGreeting();
}

$("new-session").addEventListener("click", newSession);
$("search").addEventListener("input", () => refreshSessions(true));
$("trash-link").addEventListener("click", (e) => { e.stopPropagation(); showTrash(); });
$("send").addEventListener("click", (e) => { e.stopPropagation(); closeMenus(); send(true); });
$("input").addEventListener("input", () => { renderSlashMenu(); autoGrow(); });
$("input").addEventListener("blur", (e) => {
  if (!e.relatedTarget?.closest("#send, #slash-menu")) closeSlashMenu();
});
$("input").addEventListener("keydown", (e) => {
  if (e.isComposing || e.keyCode === 229) return;
  if (slashMenuOpen() && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
    e.preventDefault();
    highlightSlash(slashIndex + (e.key === "ArrowUp" ? -1 : 1), true);
  } else if (!e.shiftKey && (e.key === "Enter" || (e.key === "Tab" && slashMenuOpen()))) {
    e.preventDefault();
    send();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !e.isComposing && e.keyCode !== 229) {
    if (lightboxOpen) { closeLightbox(); return; }
    if (!$("dialog").classList.contains("hidden")) { $("dialog-cancel").click(); return; }
    if (slashMenuOpen()) { e.preventDefault(); closeSlashMenu(); return; }
    if (state.menuOpen) { closeMenus(); return; }
    if (btwCard) { e.preventDefault(); closeSideCard(); $("input").focus(); return; }
    if (document.activeElement === $("input") && readSlash($("input").value)?.name === "btw") return;
    if ($("app").classList.contains("show-inspector")) { closeInspector(); return; }
    if (state.live && document.activeElement !== $("title-input")) stopCurrent();
  }
});
$("btn-attach").addEventListener("click", () => { if (!state.live) $("attach-input").click(); });
$("attach-input").addEventListener("change", (e) => {
  addPendingImages(e.target.files);
  e.target.value = "";
});
$("input").addEventListener("paste", (e) => {
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  const imgs = [];
  for (const item of items) {
    if (item.kind === "file" && String(item.type || "").startsWith("image/")) {
      const f = item.getAsFile();
      if (f) imgs.push(f);
    }
  }
  if (imgs.length) {
    e.preventDefault();
    addPendingImages(imgs);
  }
});
{
  const comp = $("composer");
  let dragDepth = 0;
  comp.addEventListener("dragenter", (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
      e.preventDefault();
      dragDepth += 1;
      comp.classList.add("drag-over");
    }
  });
  comp.addEventListener("dragover", (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
      e.preventDefault();
    }
  });
  comp.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) comp.classList.remove("drag-over");
  });
  comp.addEventListener("drop", (e) => {
    dragDepth = 0;
    comp.classList.remove("drag-over");
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) {
      e.preventDefault();
      addPendingImages(files);
    }
  });
}
$("lightbox-close").addEventListener("click", closeLightbox);
$("lightbox").addEventListener("click", (e) => { if (e.target === $("lightbox")) closeLightbox(); });
window.addEventListener("pagehide", closeSideCard);
document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => pickKind(b.dataset.mode)));
$("btn-team").addEventListener("click", toggleTeam);
$("btn-require-team").addEventListener("click", () => { state.requireTeam = !state.requireTeam; renderComposer(); });
$("btn-web").addEventListener("click", () => {
  state.webSearch = !state.webSearch;
  store.set("web", state.webSearch ? "on" : "off");
  renderComposer();
  if (state.status) renderModel(state.status.model, state.status.actions);
});
$("btn-effort").addEventListener("click", openEffortPopover);
$("btn-stop").addEventListener("click", stopCurrent);
$("btn-pause").addEventListener("click", async () => { try { await api("/api/sessions/" + state.current + "/pause", {}); refreshSessions(true); } catch (e) { toast(e.message, { error: true }); } });
$("btn-resume").addEventListener("click", async () => { try { await api("/api/sessions/" + state.current + "/resume", {}); refreshSessions(true); } catch (e) { toast(e.message, { error: true }); } });
$("btn-inspector").addEventListener("click", () => $("app").classList.toggle(narrow() ? "show-inspector" : "no-inspector"));
$("inspector-close").addEventListener("click", closeInspector);
$("scrim").addEventListener("click", closeInspector);
$("session-title").addEventListener("click", startRename);
$("title-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); finishRename(true); }
  if (e.key === "Escape") { e.stopPropagation(); finishRename(false); }
});
$("title-input").addEventListener("blur", () => finishRename(true));
$("plan-head").addEventListener("click", () => $("plan").classList.toggle("collapsed"));
document.querySelectorAll(".tabs button[data-tab]").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
$("file-close").addEventListener("click", () => { $("file-viewer").classList.add("hidden"); view.selectedFile = null; });
$("file-copy").addEventListener("click", () => {
  const text = $("file-code")._text || "";
  navigator.clipboard?.writeText(text).then(() => toast("Copied"));
});
$("file-preview").addEventListener("click", () => { if (view.selectedFile) previewFile(view.selectedFile); });
$("preview-reload").addEventListener("click", () => { if (view && view.previewPath) previewFile(view.previewPath); });
$("preview-open").addEventListener("click", () => { if (view && view.previewUrl) window.open(view.previewUrl, "_blank", "noopener"); });
$("holiday-toggle").addEventListener("click", () => { store.set("holiday", holidayOn() ? "off" : "on"); applyHoliday(); });

// Register bundled font bytes directly. No font URL or external request is needed.
function loadBookFaces() {
  if (!document.fonts || typeof FontFace === "undefined") return;
  for (const source of document.querySelectorAll("template[data-garamond]")) {
    const [weight, style] = source.dataset.garamond.split("-");
    const bytes = Uint8Array.from(atob(source.content.textContent), c => c.charCodeAt(0));
    const face = new FontFace("EB Garamond", bytes, { weight, style });
    document.fonts.add(face);
  }
}

if (store.get("team") === "off") state.composerMode = "solo";
$("brand-name").textContent = document.title;
loadBookFaces();
state.webSearch = store.get("web") !== "off";
view = freshView(null);
hydrateIcons();
welcome();
applyHoliday();
renderHeader();
refreshSessions(true).then(() => {
  const saved = tabStore.get("session");
  if (!state.current && saved && state.sessions.some((r) => r.id === saved)) openSession(saved);
});
refreshStatus();
setInterval(() => refreshSessions(false), 2500);
setInterval(refreshStatus, 3000);
setInterval(() => { if (state.live) refreshFiles(); }, 5000);
$("input").focus();
