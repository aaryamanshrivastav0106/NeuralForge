"use strict";
const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const pages = {
  play: [
    "Playground",
    "Send a request through your local gateway.",
    "M4 4h16v13H9l-5 4z M8 9h8M8 13h4",
  ],
  models: [
    "Models",
    "Manage local GGUF and TinyGPT models and chat with the native runtime.",
    "M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z M12 12l8-4.5M12 12v9M12 12L4 7.5",
  ],
  train: [
    "Trainer",
    "Train TinyGPT language models and MLPs locally in pure Rust.",
    "M4 17l5-5 4 4 7-9 M16 7h4v4",
  ],
  tools: [
    "Workbench",
    "Analyze up to 256 KiB of text on this device.",
    "M9 3h6M10 3v7L4 20h16l-6-10V3M8 14h8",
  ],
  evaluate: [
    "Evaluations",
    "Score predictions against reference answers.",
    "M4 4h16v16H4z M7 12l3 3 7-7",
  ],
  bench: [
    "Benchmarks",
    "Measure serial request latency and throughput.",
    "M4 20V9h4v11zM11 20V4h4v16zM18 20v-7h3v7z",
  ],
  experiments: [
    "Experiments",
    "Compare verified reports saved on this computer.",
    "M4 6h16v14H4zM4 11h16M12 11v9M8 3v5M16 3v5",
  ],
  system: [
    "Diagnostics",
    "Inspect the runtime and check the local inference server.",
    "M5 5h14v14H5zM9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3",
  ],
  activity: [
    "Activity",
    "Review recorded requests. Streaming latency measures time to response headers.",
    "M2 12h5l3-8 4 16 3-8h5",
  ],
  settings: [
    "Providers",
    "Manage routing and workspace preferences.",
    "M4 7h5m4 0h7M4 17h9m4 0h3M9 5h4v4H9zM13 15h4v4h-4z",
  ],
};
let key = "",
  unlocked = false,
  config,
  records = [],
  page = "play";
let catalog = [],
  inventory = [],
  activeReport = null,
  controller;

const svgEl = (tag, attrs = {}) => {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
};

const showError = (e) => {
  $("error").textContent = e?.message || String(e);
  $("error").hidden = false;
  $("error").focus();
};

function action(id, fn, event = "click") {
  $(id).addEventListener(event, async (e) => {
    e.preventDefault();
    $("error").hidden = true;
    const button = $(id).querySelector("button:not([type=button])") || $(id);
    if (button.disabled) return;
    button.disabled = true;
    try {
      await fn();
    } catch (err) {
      showError(err);
    } finally {
      button.disabled = false;
    }
  });
}

async function api(path, body, method = body !== undefined ? "POST" : "GET", signal) {
  const r = await fetch(path, {
    method,
    signal,
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const v = await r.json().catch(() => null);
  if (!r.ok)
    throw Error(
      v?.error?.message ||
        "Request failed (" + r.status + "). Check input size and settings.",
    );
  return v;
}

function describe(r) {
  if (r.id === "mock")
    return "Offline echo and byte histograms. No model inference.";
  if (r.id === "auto")
    return "Fallback order: " + r.routes.map(describe).join(" → ");
  return r.id + " · " + r.upstream + " · " + r.destination + " · " + r.pricing;
}

function explain() {
  const item = inventory.find((r) => r.id === $("route").value);
  $("explain").textContent = item
    ? describe(item)
    : "Choose an available route.";
}

function routes() {
  const selected = $("route").value;
  const embed = $("operation").value === "embeddings";
  $("route").replaceChildren();
  for (const r of inventory) {
    if (r.operation === (embed ? "chat" : "embeddings")) continue;
    $("route").add(
      new Option(r.id + "  ·  " + (r.upstream || r.operation), r.id),
    );
  }
  if ([...$("route").options].some((o) => o.value === selected))
    $("route").value = selected;
  explain();
}

function updateToolHelp() {
  const t = tool();
  if (t) {
    $("help").textContent = t.help;
    $("source").placeholder = t.sample;
  } else {
    $("help").textContent = "No analysis tool matches your search.";
    $("source").placeholder = "";
  }
}

function populateCatalog(query = "") {
  const current = $("kind").value;
  const q = query.trim().toLowerCase();
  const filtered = q
    ? catalog.filter(
        (t) =>
          t.name.toLowerCase().includes(q) ||
          t.id.toLowerCase().includes(q) ||
          t.group.toLowerCase().includes(q) ||
          (t.help && t.help.toLowerCase().includes(q)),
      )
    : catalog;
  $("kind").replaceChildren();
  if (!filtered.length) {
    const opt = new Option("No matching tools", "");
    opt.disabled = true;
    $("kind").append(opt);
  } else {
    const groups = new Map();
    for (const t of filtered) {
      if (!groups.has(t.group)) {
        const group = document.createElement("optgroup");
        group.label = t.group;
        groups.set(t.group, group);
        $("kind").append(group);
      }
      groups.get(t.group).append(new Option(t.name, t.id));
    }
    if (filtered.some((t) => t.id === current)) $("kind").value = current;
    else $("kind").value = filtered[0].id;
  }
  $("tool-count").textContent = q
    ? filtered.length + " / " + catalog.length + " tools"
    : catalog.length + (catalog.length === 1 ? " tool" : " tools");
  updateToolHelp();
}

function renderProviderDirectory(data) {
  const box = $("provider-directory");
  box.replaceChildren();
  const raw = Array.isArray(data) ? data : data?.providers;
  if (!Array.isArray(raw)) {
    const p = document.createElement("p");
    p.textContent = "Provider directory unavailable on this gateway version.";
    box.append(p);
    return;
  }
  const hasId = (id) => raw.some((p) => p.id === id);
  const localActive = inventory.some((r) => r.id === "local");
  const backupActive = inventory.some((r) => r.id === "backup");
  const builtins = [];
  if (!hasId("local")) {
    builtins.push({
      id: "local",
      name: "Local server",
      base_url: config?.port
        ? "http://127.0.0.1:" + config.port + "/v1"
        : "http://127.0.0.1:11434/v1",
      configured: Boolean(config?.enabled && config?.model),
      enabled_under_policy: localActive,
      free_tier_note:
        "Loopback OpenAI-compatible server (Ollama, LM Studio, llama.cpp, vLLM). Configured above.",
    });
  }
  if (!hasId("backup")) {
    builtins.push({
      id: "backup",
      name: "Local backup server",
      base_url: "http://127.0.0.1:<NEURALFORGE_BACKUP_PORT>/v1",
      key_env: null,
      model_env: "NEURALFORGE_BACKUP_MODEL",
      extra_env: ["NEURALFORGE_BACKUP_PORT"],
      configured: backupActive,
      enabled_under_policy: backupActive,
      free_tier_note:
        "Optional secondary loopback server for fallback chains (port >= 1024).",
    });
  }
  const list = [...builtins, ...raw];
  if (!list.length) {
    const p = document.createElement("p");
    p.textContent = "No providers reported.";
    box.append(p);
    return;
  }
  for (const p of list) {
    const card = document.createElement("div");
    card.className = "provider-card";
    const top = document.createElement("div");
    top.className = "provider-top";
    const title = document.createElement("span");
    title.className = "provider-title";
    title.textContent = p.name || p.id;
    const pill = document.createElement("span");
    if (p.enabled_under_policy) {
      pill.className = "pill pill-ok";
      pill.textContent = "Active";
    } else if (p.configured) {
      pill.className = "pill pill-warn";
      pill.textContent = "Blocked by policy";
    } else {
      pill.className = "pill pill-off";
      pill.textContent = "Not configured";
    }
    top.append(title, pill);
    card.append(top);
    if (p.base_url) {
      const url = document.createElement("div");
      url.className = "provider-url";
      url.textContent = p.base_url;
      card.append(url);
    }
    const envNames = [
      p.key_env,
      ...(Array.isArray(p.extra_env) ? p.extra_env : []),
      p.model_env,
      p.embedding_env,
      p.free_env,
    ].filter(Boolean);
    if (envNames.length) {
      const envBox = document.createElement("div");
      envBox.className = "provider-env";
      envBox.textContent = envNames.join("\n");
      card.append(envBox);
    }
    if (p.free_tier_note) {
      const note = document.createElement("div");
      note.className = "provider-note";
      note.textContent = p.free_tier_note;
      card.append(note);
    }
    if (envNames.length) {
      const actions = document.createElement("div");
      actions.className = "provider-actions";
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "plain sm";
      copyBtn.textContent = "Copy env setup";
      copyBtn.onclick = async () => {
        const lines = [];
        if (p.key_env) lines.push(p.key_env + "=YOUR_API_KEY_HERE");
        for (const extra of Array.isArray(p.extra_env) ? p.extra_env : []) {
          lines.push(extra + "=1234");
        }
        if (p.model_env) lines.push(p.model_env + "=MODEL_ID_HERE");
        if (p.embedding_env)
          lines.push("# " + p.embedding_env + "=EMBEDDING_MODEL_ID");
        if (p.free_env)
          lines.push("# " + p.free_env + "=1  # set only if tier is free");
        try {
          await navigator.clipboard.writeText(lines.join("\n"));
          copyBtn.textContent = "Copied";
          setTimeout(() => (copyBtn.textContent = "Copy env setup"), 1400);
        } catch (err) {
          showError(err);
        }
      };
      actions.append(copyBtn);
      card.append(actions);
    }
    box.append(card);
  }
}

async function loadProviders() {
  try {
    const info = await api("/api/providers");
    renderProviderDirectory(info);
  } catch {
    renderProviderDirectory(null);
  }
}

async function refresh() {
  config = await api("/api/config");
  inventory = (await api("/v1/models")).data;
  $("inventory").replaceChildren(
    ...inventory.map((r) => {
      const el = document.createElement("p");
      el.textContent = describe(r);
      return el;
    }),
  );
  $("target").replaceChildren(
    ...inventory
      .filter((x) => ["mock", "local"].includes(x.id))
      .map(
        (r) => new Option(r.id + " · " + (r.upstream || "Offline echo"), r.id),
      ),
  );
  $("evalmodel").replaceChildren(
    ...Array.from($("target").options, (o) => new Option(o.text, o.value)),
  );
  routes();
  if (!catalog.length) {
    catalog = await api("/api/catalog");
    populateCatalog($("tool-search").value);
  }
  for (const id of ["port", "timeout", "model", "mode", "policy", "history"])
    $(id).value = config[id];
  $("enabled").checked = config.enabled;
  await Promise.all([reports(), loadProviders(), loadModels(true)]);
  if (page === "activity") await activity();
}

function renderRouteStats(statsData) {
  const wrap = $("route-stats");
  const meta = $("route-stats-meta");
  wrap.replaceChildren();
  if (!statsData || !Array.isArray(statsData.by_route)) {
    meta.textContent = "Unavailable";
    const p = document.createElement("p");
    p.textContent = "Per-route telemetry is unavailable on this gateway version.";
    wrap.append(p);
    return;
  }
  const bits = [];
  if (Number.isFinite(statsData.fallback_requests))
    bits.push(statsData.fallback_requests + " fallbacks");
  if (Number.isFinite(statsData.stream_requests))
    bits.push(statsData.stream_requests + " SSE");
  if (Number.isFinite(statsData.total_tokens))
    bits.push(statsData.total_tokens.toLocaleString() + " tok");
  meta.textContent = bits.length ? bits.join(" · ") : "Summary";
  if (!statsData.by_route.length) {
    const p = document.createElement("p");
    p.textContent = "No routed requests recorded yet.";
    wrap.append(p);
    return;
  }
  table("route-stats", [
    ["Route", "Reqs", "Errors", "Error %", "p50 ms", "p95 ms", "Mean ms", "Tokens"],
    ...statsData.by_route.map((x) => [
      x.route ?? "—",
      x.requests ?? 0,
      x.errors ?? 0,
      Number.isFinite(x.error_rate) ? (x.error_rate * 100).toFixed(1) + "%" : "—",
      Number.isFinite(x.p50_ms) ? x.p50_ms.toFixed(1) : "—",
      Number.isFinite(x.p95_ms) ? x.p95_ms.toFixed(1) : "—",
      Number.isFinite(x.mean_ms) ? x.mean_ms.toFixed(1) : "—",
      x.tokens ?? "—",
    ]),
  ]);
}

async function activity() {
  const [usageRes, statsRes] = await Promise.allSettled([
    api("/api/usage"),
    api("/api/stats"),
  ]);
  if (usageRes.status === "rejected") throw usageRes.reason;
  records = usageRes.value;
  const stats = $("stats");
  stats.replaceChildren();
  const avg = records.length
    ? records.reduce((n, r) => n + r.ms, 0) / records.length
    : 0;
  for (const [name, value] of [
    ["Requests", records.length],
    ["Mean latency", records.length ? avg.toFixed(1) + " ms" : "—"],
    ["Failures", records.filter((r) => r.status >= 400).length],
  ]) {
    const div = document.createElement("div");
    div.className = "card";
    div.textContent = name;
    const b = document.createElement("strong");
    b.textContent = value;
    div.append(b);
    stats.append(div);
  }
  renderRouteStats(statsRes.status === "fulfilled" ? statsRes.value : null);
  const tbody = document.querySelector("#activity tbody");
  tbody.replaceChildren();
  for (const r of records.slice().reverse()) {
    const tr = tbody.insertRow();
    for (const cell of [
      new Date(r.at * 1000).toLocaleString(),
      r.requested === "auto"
        ? (r.attempts || []).map((x) => x.alias + " " + x.status).join(" → ")
        : r.model,
      r.endpoint + (r.stream ? " · SSE" : ""),
      r.status,
      r.ms.toFixed(2) + " ms",
      r.tokens ?? "—",
    ])
      tr.insertCell().textContent = cell;
  }
  $("empty").textContent = records.length
    ? ""
    : "Run a request in Playground to see it here.";
}

function navigate(id) {
  page = id;
  $("heading").textContent = $("crumb").textContent = pages[id][0];
  $("intro").textContent = pages[id][1];
  for (const k of Object.keys(pages)) {
    $(k).hidden = k !== id;
    const btn = $("nav-" + k);
    btn.classList.toggle("active", k === id);
    if (k === id) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  }
  $("error").hidden = true;
  if (id === "models") loadModels(false).catch(showError);
  if (id === "system") doctor().catch(showError);
  if (id === "experiments") reports().catch(showError);
  if (id === "activity") activity().catch(showError);
  if (id === "settings") loadProviders().catch(() => {});
}

for (const [id, [title, , path]] of Object.entries(pages)) {
  const b = document.createElement("button");
  b.id = "nav-" + id;
  const icon = svgEl("svg", {
    width: 20,
    height: 20,
    viewBox: "0 0 24 24",
    stroke: "currentColor",
    "stroke-width": 1.7,
    "stroke-linejoin": "round",
    fill: "none",
    "aria-hidden": "true",
  });
  icon.append(svgEl("path", { d: path }));
  b.append(icon, title);
  b.onclick = () => navigate(id);
  document.querySelector("nav").append(b);
}
document.querySelector("nav").hidden = true;

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("error").hidden) {
    $("error").hidden = true;
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k" && unlocked) {
    e.preventDefault();
    if (page !== "tools") navigate("tools");
    $("tool-search").focus();
    $("tool-search").select();
  }
});

action(
  "unlock",
  async () => {
    key = $("key").value.trim();
    $("key").value = "";
    await refresh();
    unlocked = true;
    $("login").hidden = true;
    document.querySelector("nav").hidden =
      $("studio").hidden =
      $("lock").hidden =
        false;
    navigate("play");
  },
  "submit",
);
$("lock").onclick = () => location.reload();
action("refresh", refresh);
$("route").onchange = explain;
$("operation").onchange = routes;

async function streamChat(payload, model, start) {
  const r = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ ...payload, stream: true }),
  });
  if (!r.ok) {
    const v = await r.json().catch(() => null);
    throw Error(
      v?.error?.message ||
        "Request failed (" + r.status + "). Check input size and settings.",
    );
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "",
    out = "",
    ttft = null;
  $("answer").textContent = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) !== -1) {
      const line = buf.slice(0, nl).replace(/\r$/, "").trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") {
        const total = performance.now() - start;
        if (!out) $("answer").textContent = "(empty stream)";
        $("timing").textContent =
          model +
          "   ·   SSE" +
          (ttft !== null ? "   ·   TTFT " + ttft.toFixed(1) + " ms" : "") +
          "   ·   " +
          total.toFixed(1) +
          " ms total";
        return;
      }
      let chunk;
      try {
        chunk = JSON.parse(data);
      } catch {
        continue;
      }
      const delta =
        chunk?.choices?.[0]?.delta?.content ??
        chunk?.choices?.[0]?.message?.content;
      if (typeof delta === "string" && delta.length > 0) {
        if (ttft === null) ttft = performance.now() - start;
        out += delta;
        $("answer").textContent = out;
      }
    }
  }
  if (!out) $("answer").textContent = "(empty stream)";
  $("timing").textContent =
    model +
    "   ·   SSE" +
    (ttft !== null ? "   ·   TTFT " + ttft.toFixed(1) + " ms" : "") +
    "   ·   " +
    (performance.now() - start).toFixed(1) +
    " ms total";
}

action("run", async () => {
  const text = $("prompt").value,
    model = $("route").value,
    op = $("operation").value;
  if (!text.trim()) throw Error("Enter text before running.");
  const dest = inventory.find((r) => r.id === model);
  if (
    dest &&
    (dest.routes || [dest]).some((r) =>
      r.destination?.startsWith("https://"),
    ) &&
    !confirm(
      "Send this input outside this computer? Charges may apply. " +
        describe(dest),
    )
  )
    return;
  const start = performance.now();
  $("blank").hidden = true;
  $("answer").textContent = "Running…";
  $("timing").textContent = "";
  try {
    if (op === "embeddings") {
      const v = await api("/v1/embeddings", {
        model,
        input: text,
        encoding_format: "float",
      });
      $("answer").textContent = JSON.stringify(v.data[0].embedding, null, 2);
      $("timing").textContent =
        model +
        "   ·   " +
        (performance.now() - start).toFixed(1) +
        " ms round trip";
      return;
    }
    const messages = [];
    const sys = $("system-prompt").value.trim();
    if (sys) messages.push({ role: "system", content: sys });
    messages.push({ role: "user", content: text });
    const payload = { model, messages };
    const tempRaw = $("temperature").value.trim();
    if (tempRaw !== "") {
      const temp = Number(tempRaw);
      if (!Number.isFinite(temp) || temp < 0 || temp > 2)
        throw Error("Temperature must be between 0 and 2.");
      payload.temperature = temp;
    }
    const maxTokRaw = $("max-tokens").value.trim();
    if (maxTokRaw !== "") {
      const maxTok = Number(maxTokRaw);
      if (!Number.isInteger(maxTok) || maxTok < 1 || maxTok > 32768)
        throw Error("Max tokens must be an integer between 1 and 32768.");
      payload.max_tokens = maxTok;
    }
    if ($("stream-toggle").checked) {
      await streamChat(payload, model, start);
      return;
    }
    const v = await api("/v1/chat/completions", payload);
    $("answer").textContent = v.choices[0].message.content;
    $("timing").textContent =
      model +
      "   ·   " +
      (performance.now() - start).toFixed(1) +
      " ms round trip";
  } catch (e) {
    $("answer").textContent = "Request failed";
    throw e;
  }
});
$("prompt").onkeydown = (e) => {
  if (e.ctrlKey && e.key === "Enter") $("run").click();
};
action("copy", async () => {
  await navigator.clipboard.writeText($("answer").textContent);
  $("copy").textContent = "Copied";
  setTimeout(() => ($("copy").textContent = "Copy"), 1400);
});

const tool = () => catalog.find((t) => t.id === $("kind").value);
$("tool-search").oninput = () => populateCatalog($("tool-search").value);
$("kind").onchange = updateToolHelp;
$("sample").onclick = () => {
  const t = tool();
  if (t) $("source").value = t.sample;
};
action("analyze", async () => {
  const t = tool();
  if (!t) throw Error("Choose an analysis tool.");
  const btn = $("analyze");
  btn.textContent = "Analyzing…";
  try {
    const result = await api("/api/analyze", {
      kind: t.id,
      text: $("source").value,
      save: $("persist").checked,
    });
    render(result);
    if (result.record) await reports();
  } finally {
    btn.textContent = "Analyze →";
  }
});
action(
  "save",
  async () => {
    $("saved").textContent = "";
    await api(
      "/api/config",
      {
        ...config,
        mode: $("mode").value,
        policy: $("policy").value,
        model: $("model").value.trim(),
        enabled: $("enabled").checked,
        port: +$("port").value,
        timeout: +$("timeout").value,
        history: +$("history").value,
      },
      "PUT",
    );
    await refresh();
    $("saved").textContent = "Saved on this computer.";
  },
  "submit",
);
action("discover", async () => {
  $("found").textContent = "";
  await api("/api/discover", undefined, "DELETE");
  $("found").textContent = JSON.stringify(await api("/api/discover"), null, 2);
});
action("clear-usage", async () => {
  if (!confirm("Clear all recorded usage history on this computer?")) return;
  await api("/api/usage", undefined, "DELETE");
  await activity();
});
$("export").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(records, null, 2)], { type: "application/json" }),
  );
  link.download = "neuralforge-usage.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

const pretty = (n) =>
  Number.isInteger(n)
    ? n.toLocaleString()
    : Number(n.toPrecision(5)).toString();
function numbers(obj, prefix = "", depth = 0) {
  const out = [];
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === "number" && Number.isFinite(v)) out.push([prefix + k, v]);
    else if (v && typeof v === "object" && !Array.isArray(v) && depth < 2)
      out.push(...numbers(v, prefix + k + ".", depth + 1));
  }
  return out;
}
function metrics(id, obj) {
  const el = $(id);
  el.replaceChildren();
  for (const [k, v] of numbers(obj).slice(0, 8)) {
    const d = document.createElement("div"),
      n = document.createElement("strong"),
      label = document.createElement("small");
    label.textContent = k.replaceAll("_", " ").replaceAll(".", " · ");
    n.textContent = pretty(v);
    d.append(label, n);
    el.append(d);
  }
}
function table(id, rows) {
  const t = document.createElement("table");
  rows.forEach((row, i) => {
    const tr = t.insertRow();
    for (const value of row) {
      const td = document.createElement(i === 0 ? "th" : "td");
      td.textContent = value;
      tr.append(td);
    }
  });
  $(id).replaceChildren(t);
}

// --- CSP-safe Chart Helpers (Canvas + SVG attributes only, zero inline styles) ---

function makeHeading(text) {
  const h = document.createElement("div");
  h.className = "chart-heading";
  h.textContent = text;
  return h;
}

function makeCaption(text) {
  const c = document.createElement("div");
  c.className = "chart-caption";
  c.textContent = text;
  return c;
}

function makeBarList(items, color = "#6046d9", maxOverride = null) {
  const list = document.createElement("div");
  list.className = "chart-bar-list";
  const maxVal =
    maxOverride !== null && maxOverride > 0
      ? maxOverride
      : Math.max(...items.map((x) => Math.max(0, x.value)), 1e-9);
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "chart-bar-row";
    const lbl = document.createElement("span");
    lbl.className = "chart-bar-label";
    lbl.textContent = item.label;
    lbl.title = item.label;
    const svg = svgEl("svg", {
      viewBox: "0 0 200 14",
      preserveAspectRatio: "none",
      class: "chart-bar-svg",
      "aria-hidden": "true",
    });
    svg.append(
      svgEl("rect", {
        x: 0,
        y: 2,
        width: 200,
        height: 10,
        rx: 5,
        fill: "#eceef6",
      }),
    );
    const w = Math.max(0, Math.min(200, (Math.max(0, item.value) / maxVal) * 200));
    if (w > 0) {
      svg.append(
        svgEl("rect", {
          x: 0,
          y: 2,
          width: w.toFixed(1),
          height: 10,
          rx: 5,
          fill: item.color || color,
        }),
      );
    }
    const val = document.createElement("span");
    val.className = "chart-bar-val";
    val.textContent = item.text ?? pretty(item.value);
    row.append(lbl, svg, val);
    list.append(row);
  }
  return list;
}

function drawTrainingChart(chart, samples) {
  const canvas = document.createElement("canvas");
  canvas.width = 660;
  canvas.height = 250;
  canvas.setAttribute(
    "aria-label",
    "Loss by step. Violet is training, green is validation, dashed vertical marks best step.",
  );
  chart.append(canvas);
  const ctx = canvas.getContext("2d");
  const padL = 54,
    padR = 18,
    padT = 18,
    padB = 46;
  const W = canvas.width - padL - padR,
    H = canvas.height - padT - padB;
  const vals = samples
    .flatMap((t) => [t.loss, t.val_loss])
    .filter(Number.isFinite);
  if (!vals.length) return;
  const max = Math.max(...vals),
    min = Math.min(...vals);
  const span = max - min || 1;
  const xAt = (i) => padL + (i * W) / Math.max(1, samples.length - 1);
  const yAt = (v) => padT + H - ((v - min) * H) / span;

  // Gridlines & Y labels
  ctx.strokeStyle = "#e6e8f2";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6a7087";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let g = 0; g <= 4; g++) {
    const v = min + (span * g) / 4;
    const y = yAt(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + W, y);
    ctx.stroke();
    ctx.fillText(pretty(v), padL - 6, y);
  }

  // X min/max step labels
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("step " + (samples[0].step ?? 0), padL, padT + H + 8);
  ctx.textAlign = "right";
  ctx.fillText(
    "step " + (samples[samples.length - 1].step ?? samples.length - 1),
    padL + W,
    padT + H + 8,
  );

  // Best-step marker (lowest val_loss, fallback to loss)
  const metricKey = samples.some((p) => Number.isFinite(p.val_loss))
    ? "val_loss"
    : "loss";
  let bestIdx = -1,
    bestVal = Infinity;
  samples.forEach((p, i) => {
    if (Number.isFinite(p[metricKey]) && p[metricKey] < bestVal) {
      bestVal = p[metricKey];
      bestIdx = i;
    }
  });
  if (bestIdx >= 0) {
    const bx = xAt(bestIdx);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(bx, padT);
    ctx.lineTo(bx, padT + H);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#b45309";
    ctx.textAlign = bestIdx > samples.length / 2 ? "right" : "left";
    ctx.fillText(
      "best " + (samples[bestIdx].step ?? bestIdx),
      bestIdx > samples.length / 2 ? bx - 4 : bx + 4,
      padT + 2,
    );
  }

  // Curves & dots
  let legendX = padL;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const [k, color, label] of [
    ["loss", "#6046d9", "Training"],
    ["val_loss", "#0d8166", "Validation"],
  ]) {
    if (!samples.some((p) => Number.isFinite(p[k]))) continue;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    samples.forEach((p, i) => {
      if (!Number.isFinite(p[k])) return;
      const x = xAt(i),
        y = yAt(p[k]);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = color;
    if (samples.length <= 40) {
      samples.forEach((p, i) => {
        if (!Number.isFinite(p[k])) return;
        ctx.beginPath();
        ctx.arc(xAt(i), yAt(p[k]), 3, 0, Math.PI * 2);
        ctx.fill();
      });
    }
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.fillRect(legendX, canvas.height - 16, 12, 4);
    ctx.fillText(label, legendX + 16, canvas.height - 14);
    legendX += 105;
  }
}

function drawCalibrationChart(chart, r) {
  const bins = Array.isArray(r.bins) ? r.bins.filter((b) => b.count > 0) : [];
  if (!bins.length) return;
  const canvas = document.createElement("canvas");
  canvas.width = 620;
  canvas.height = 240;
  canvas.setAttribute(
    "aria-label",
    "Calibration reliability diagram comparing confidence against observed accuracy.",
  );
  chart.append(canvas);
  const ctx = canvas.getContext("2d");
  const padL = 44,
    padR = 16,
    padT = 16,
    padB = 34;
  const W = canvas.width - padL - padR,
    H = canvas.height - padT - padB;
  const xAt = (v) => padL + Math.max(0, Math.min(1, v)) * W;
  const yAt = (v) => padT + H - Math.max(0, Math.min(1, v)) * H;

  // Grid & axes
  ctx.strokeStyle = "#e6e8f2";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6a7087";
  ctx.font = "11px Consolas, monospace";
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath();
    ctx.moveTo(padL, yAt(t));
    ctx.lineTo(padL + W, yAt(t));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(t.toFixed(2), padL - 6, yAt(t));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of [0, 0.5, 1]) ctx.fillText(t.toFixed(1), xAt(t), padT + H + 6);

  // Bin count histogram bars along bottom (up to 30% height)
  const maxCount = Math.max(...bins.map((b) => b.count), 1);
  ctx.fillStyle = "#d9d4fa";
  for (const b of bins) {
    const bw = Math.max(6, (b.high - b.low) * W - 2);
    const bh = (b.count / maxCount) * H * 0.28;
    ctx.fillRect(xAt(b.low) + 1, padT + H - bh, bw, bh);
  }

  // Perfect calibration diagonal
  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = "#8a90a8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(xAt(0), yAt(0));
  ctx.lineTo(xAt(1), yAt(1));
  ctx.stroke();
  ctx.restore();

  // Observed accuracy curve
  ctx.strokeStyle = "#6046d9";
  ctx.fillStyle = "#6046d9";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  bins.forEach((b, i) => {
    const x = xAt(b.avg_confidence),
      y = yAt(b.avg_accuracy);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  for (const b of bins) {
    ctx.beginPath();
    ctx.arc(xAt(b.avg_confidence), yAt(b.avg_accuracy), 4, 0, Math.PI * 2);
    ctx.fill();
  }
  chart.append(
    makeCaption(
      "Reliability diagram · Dashed = perfect · Violet = observed accuracy · Bars = bin counts · ECE " +
        (Number.isFinite(r.ece) ? r.ece.toFixed(4) : "—"),
    ),
  );
}

function drawUnitCurveCanvas(title, points, xKey, yKey, color, diag, baselineY) {
  const wrap = document.createElement("div");
  const canvas = document.createElement("canvas");
  canvas.width = 310;
  canvas.height = 230;
  canvas.setAttribute("aria-label", title);
  const ctx = canvas.getContext("2d");
  const padL = 38,
    padR = 12,
    padT = 22,
    padB = 28;
  const W = canvas.width - padL - padR,
    H = canvas.height - padT - padB;
  const xAt = (v) => padL + Math.max(0, Math.min(1, v)) * W;
  const yAt = (v) => padT + H - Math.max(0, Math.min(1, v)) * H;

  ctx.fillStyle = "#262a42";
  ctx.font = "bold 12px Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, padL, 13);

  ctx.strokeStyle = "#e6e8f2";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6a7087";
  ctx.font = "10px Consolas, monospace";
  for (const t of [0, 0.5, 1]) {
    ctx.beginPath();
    ctx.moveTo(padL, yAt(t));
    ctx.lineTo(padL + W, yAt(t));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(t.toFixed(1), padL - 5, yAt(t));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(t.toFixed(1), xAt(t), padT + H + 5);
  }
  if (diag) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#9aa0b8";
    ctx.beginPath();
    ctx.moveTo(xAt(0), yAt(0));
    ctx.lineTo(xAt(1), yAt(1));
    ctx.stroke();
    ctx.restore();
  }
  if (Number.isFinite(baselineY)) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#9aa0b8";
    ctx.beginPath();
    ctx.moveTo(xAt(0), yAt(baselineY));
    ctx.lineTo(xAt(1), yAt(baselineY));
    ctx.stroke();
    ctx.restore();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = xAt(p[xKey]),
      y = yAt(p[yKey]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  wrap.append(canvas);
  return wrap;
}

function drawRocPrChart(chart, r) {
  const dual = document.createElement("div");
  dual.className = "chart-dual";
  if (Array.isArray(r.roc_curve) && r.roc_curve.length) {
    const auroc = Number.isFinite(r.auroc) ? r.auroc.toFixed(3) : "—";
    dual.append(
      drawUnitCurveCanvas(
        "ROC curve (AUROC " + auroc + ")",
        r.roc_curve,
        "fpr",
        "tpr",
        "#6046d9",
        true,
        null,
      ),
    );
  }
  if (Array.isArray(r.pr_curve) && r.pr_curve.length) {
    const ap = Number.isFinite(r.average_precision)
      ? r.average_precision.toFixed(3)
      : "—";
    const base =
      Number.isFinite(r.positives) && r.count > 0 ? r.positives / r.count : null;
    dual.append(
      drawUnitCurveCanvas(
        "PR curve (AP " + ap + ")",
        r.pr_curve,
        "recall",
        "precision",
        "#0d8166",
        false,
        base,
      ),
    );
  }
  if (dual.children.length) chart.append(dual);
}

function drawVramChart(chart, r) {
  const parts = [
    ["Weights", r.weights_gb, "#6046d9"],
    ["KV cache", r.kv_cache_gb, "#0d8166"],
    ["Activations", r.activations_gb, "#d97706"],
    ["Overhead", r.overhead_gb, "#64748b"],
  ].filter(([, v]) => Number.isFinite(v) && v >= 0);
  if (!parts.length) return;
  const total = parts.reduce((s, [, v]) => s + v, 0) || 1;
  const stacked = svgEl("svg", {
    viewBox: "0 0 400 26",
    preserveAspectRatio: "none",
    class: "chart-bar-svg",
    "aria-label": "VRAM memory breakdown stacked bar",
  });
  let x = 0;
  for (const [, v, color] of parts) {
    const w = (v / total) * 400;
    if (w > 0) {
      stacked.append(
        svgEl("rect", {
          x: x.toFixed(1),
          y: 2,
          width: w.toFixed(1),
          height: 22,
          fill: color,
        }),
      );
      x += w;
    }
  }
  chart.append(makeHeading("VRAM breakdown (" + total.toFixed(2) + " GB total)"));
  chart.append(stacked);
  chart.append(
    makeBarList(
      parts.map(([label, v, color]) => ({
        label,
        value: v,
        color,
        text: v.toFixed(2) + " GB",
      })),
      "#6046d9",
      total,
    ),
  );
  if (typeof r.fits_vram === "boolean") {
    chart.append(
      makeCaption(
        r.fits_vram
          ? "Fits within specified VRAM budget."
          : "Exceeds specified VRAM budget.",
      ),
    );
  }
}

function drawQuantCompareChart(chart, r) {
  const rows = r.comparisons || r.table || r.quants || r.results || [];
  if (!Array.isArray(rows) || !rows.length) return;
  chart.append(makeHeading("Weights size (GB)"));
  chart.append(
    makeBarList(
      rows
        .filter((x) => Number.isFinite(x.weights_gb))
        .map((x) => ({
          label: x.quant || x.dtype || x.name || "?",
          value: x.weights_gb,
          color: x.fits_vram === false ? "#c2410c" : "#6046d9",
          text: x.weights_gb.toFixed(2) + " GB",
        })),
    ),
  );
  const tps = rows.filter((x) => Number.isFinite(x.theoretical_max_tok_s));
  if (tps.length) {
    chart.append(makeHeading("Theoretical max throughput (tok/s)"));
    chart.append(
      makeBarList(
        tps.map((x) => ({
          label: x.quant || x.dtype || x.name || "?",
          value: x.theoretical_max_tok_s,
          color: "#0d8166",
          text: x.theoretical_max_tok_s.toFixed(1) + " tok/s",
        })),
      ),
    );
  }
}

function drawHpoChart(chart, r) {
  const trials = r.trials || r.top_trials || [];
  if (!Array.isArray(trials) || !trials.length) return;
  const pts = trials.filter((t) => Number.isFinite(t.score));
  if (!pts.length) return;
  const minimize = r.direction === "minimize";
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 220;
  canvas.setAttribute("aria-label", "HPO trial score progression.");
  chart.append(canvas);
  const ctx = canvas.getContext("2d");
  const padL = 52,
    padR = 16,
    padT = 18,
    padB = 34;
  const W = canvas.width - padL - padR,
    H = canvas.height - padT - padB;
  const scores = pts.map((t) => t.score);
  const min = Math.min(...scores),
    max = Math.max(...scores),
    span = max - min || 1;
  const xAt = (i) => padL + (i * W) / Math.max(1, pts.length - 1);
  const yAt = (v) => padT + H - ((v - min) * H) / span;

  ctx.strokeStyle = "#e6e8f2";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#6a7087";
  ctx.font = "11px Consolas, monospace";
  for (let g = 0; g <= 4; g++) {
    const v = min + (span * g) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, yAt(v));
    ctx.lineTo(padL + W, yAt(v));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(pretty(v), padL - 6, yAt(v));
  }

  // Running best curve
  let best = minimize ? Infinity : -Infinity;
  ctx.strokeStyle = "#0d8166";
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach((t, i) => {
    best = minimize ? Math.min(best, t.score) : Math.max(best, t.score);
    const x = xAt(i),
      y = yAt(best);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Trial scatter dots
  pts.forEach((t, i) => {
    const isBest = t.score === best;
    ctx.fillStyle = isBest ? "#d97706" : "#6046d9";
    ctx.beginPath();
    ctx.arc(xAt(i), yAt(t.score), isBest ? 5 : 3.5, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = "#6a7087";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("trial 1", padL, padT + H + 8);
  ctx.textAlign = "right";
  ctx.fillText("trial " + pts.length, padL + W, padT + H + 8);
  chart.append(
    makeCaption("Violet = trial score · Green = running best · Gold = best"),
  );
}

function drawTraceChart(chart, r) {
  const spans = r.slowest_spans || r.traces_summary || [];
  if (!Array.isArray(spans) || !spans.length) return;
  const rows = spans.slice(0, 12);
  const items = rows.map((s) => {
    const dur = s.duration_ms ?? s.total_ms ?? s.ms ?? 0;
    const isErr = s.status === "error" || s.errors > 0;
    return {
      label: s.name || s.span_id || s.trace_id || "span",
      value: Number.isFinite(dur) ? dur : 0,
      color: isErr ? "#c2410c" : "#6046d9",
      text: (Number.isFinite(dur) ? dur.toFixed(1) : "0") + " ms",
    };
  });
  chart.append(makeHeading("Slowest spans / traces (waterfall)"));
  chart.append(makeBarList(items));
}

function drawPiiSafetyChart(chart, r) {
  const sev = ["low", "medium", "high", "critical"].includes(r.severity)
    ? r.severity
    : "low";
  const banner = document.createElement("div");
  banner.className = "risk-banner sev-" + sev;
  const score = document.createElement("strong");
  score.textContent = "Risk " + (r.risk_score ?? 0) + "/100";
  const pill = document.createElement("span");
  pill.className = "pill";
  pill.textContent = sev.toUpperCase();
  const total = document.createElement("span");
  total.textContent = (r.total_findings ?? 0) + " findings";
  banner.append(score, pill, total);
  chart.append(banner);
  const items = [];
  for (const [k, v] of Object.entries(r.pii_counts || {})) {
    if (v > 0) items.push({ label: "PII: " + k, value: v, color: "#c2410c" });
  }
  for (const [k, v] of Object.entries(r.injection_counts || {})) {
    if (v > 0) items.push({ label: "Inj: " + k, value: v, color: "#6046d9" });
  }
  if (items.length) {
    items.sort((a, b) => b.value - a.value);
    chart.append(makeBarList(items));
  }
}

function drawChunkingChart(chart, r) {
  const chunks = Array.isArray(r.chunks) ? r.chunks : [];
  if (!chunks.length) return;
  const useTokens = chunks.some((c) => Number.isFinite(c.tokens));
  const vals = chunks
    .map((c) => (useTokens ? c.tokens : c.chars))
    .filter(Number.isFinite);
  if (!vals.length) return;
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 190;
  canvas.setAttribute("aria-label", "Chunk size histogram.");
  chart.append(canvas);
  const ctx = canvas.getContext("2d");
  const padL = 40,
    padR = 14,
    padT = 18,
    padB = 28;
  const W = canvas.width - padL - padR,
    H = canvas.height - padT - padB;
  const max = Math.max(...vals, 1);
  const gap = 3;
  const bw = Math.max(2, W / vals.length - gap);
  ctx.fillStyle = "#6046d9";
  vals.forEach((v, i) => {
    const bh = (v / max) * H;
    ctx.fillRect(padL + i * (bw + gap), padT + H - bh, bw, bh);
  });
  ctx.fillStyle = "#6a7087";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(pretty(max), padL - 5, padT + 4);
  ctx.fillText("0", padL - 5, padT + H);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("chunk 1", padL, padT + H + 6);
  ctx.textAlign = "right";
  ctx.fillText("chunk " + vals.length, padL + W, padT + H + 6);
  chart.append(
    makeCaption("Chunk sizes in " + (useTokens ? "tokens" : "chars")),
  );
}

function render(result) {
  activeReport = result;
  const r = result.record?.report || result.report || result;
  const kind = r.kind || r.tool;
  $("download").disabled = false;
  $("copy-report").disabled = false;
  $("report").textContent = JSON.stringify(result, null, 2);
  metrics(
    "summary",
    kind === "classification"
      ? {
          accuracy: r.accuracy,
          macro_f1: r.macro?.f1,
          weighted_f1: r.weighted?.f1,
          valid_rows: r.valid_rows,
          invalid_rows: r.invalid_rows,
          malformed_rows: r.malformed_rows,
        }
      : r,
  );
  const chart = $("chart");
  chart.replaceChildren();
  if (kind === "training" && r.trajectory?.length) {
    drawTrainingChart(chart, r.trajectory);
  } else if (kind === "classification" && r.labels && r.confusion_matrix) {
    table("chart", [
      ["True / predicted", ...r.labels],
      ...r.labels.map((label) => [
        label,
        ...r.labels.map((other) => r.confusion_matrix[label][other]),
      ]),
    ]);
  } else if (kind === "tokenizer") {
    const meter = document.createElement("meter");
    meter.max = r.window;
    meter.value = r.tokens;
    meter.setAttribute("aria-label", "Token usage");
    chart.append(meter);
    const pct = r.window > 0 ? ((r.tokens / r.window) * 100).toFixed(1) : "0";
    chart.append(
      makeCaption(
        r.tokens.toLocaleString() +
          " / " +
          r.window.toLocaleString() +
          " tokens (" +
          pct +
          "%)",
      ),
    );
  } else if (kind === "calibration") {
    drawCalibrationChart(chart, r);
  } else if (kind === "roc-pr") {
    drawRocPrChart(chart, r);
  } else if (kind === "vram") {
    drawVramChart(chart, r);
  } else if (kind === "quant-compare") {
    drawQuantCompareChart(chart, r);
  } else if (kind === "bm25" && Array.isArray(r.results)) {
    for (const q of r.results.slice(0, 5)) {
      if (!Array.isArray(q.hits) || !q.hits.length) continue;
      chart.append(makeHeading("Query: " + (q.query_id || "query")));
      chart.append(
        makeBarList(
          q.hits.map((h) => ({
            label: h.doc_id || "doc",
            value: h.score ?? 0,
            text: Number.isFinite(h.score) ? h.score.toFixed(3) : "0",
          })),
        ),
      );
    }
  } else if (kind === "neighbors" && Array.isArray(r.neighbors)) {
    chart.append(makeHeading("Nearest neighbors (cosine similarity)"));
    chart.append(
      makeBarList(
        r.neighbors.map((h) => ({
          label: h.id ? h.id : "#" + h.index,
          value: Math.max(0, h.cosine_similarity ?? 0),
          text: Number.isFinite(h.cosine_similarity)
            ? h.cosine_similarity.toFixed(4)
            : "0",
        })),
        "#6046d9",
        1,
      ),
    );
  } else if (kind === "fusion" && Array.isArray(r.top)) {
    chart.append(makeHeading("Reciprocal rank fusion scores"));
    chart.append(
      makeBarList(
        r.top.slice(0, 15).map((h) => ({
          label: h.id || "item",
          value: h.score ?? 0,
          text: Number.isFinite(h.score) ? h.score.toFixed(4) : "0",
        })),
      ),
    );
  } else if (kind === "hpo") {
    drawHpoChart(chart, r);
  } else if (kind === "trace") {
    drawTraceChart(chart, r);
  } else if (kind === "pii-safety") {
    drawPiiSafetyChart(chart, r);
  } else if (kind === "chunking") {
    drawChunkingChart(chart, r);
  }
}

$("import").onchange = async () => {
  const f = $("import").files[0];
  if (!f) return;
  try {
    if (f.size > 262144) throw Error("Choose a UTF-8 file up to 256 KiB.");
    $("source").value = new TextDecoder("utf-8", { fatal: true }).decode(
      await f.arrayBuffer(),
    );
  } catch (e) {
    showError(e);
  }
};
action("copy-report", async () => {
  if (!activeReport) return;
  await navigator.clipboard.writeText(JSON.stringify(activeReport, null, 2));
  $("copy-report").textContent = "Copied";
  setTimeout(() => ($("copy-report").textContent = "Copy JSON"), 1400);
});
$("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(activeReport, null, 2)], {
      type: "application/json",
    }),
  );
  link.download = "neuralforge-analysis.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
async function reports() {
  const entries = await api("/api/experiments");
  const ids = entries.map((e) => e.id);
  for (const name of ["reports", "base", "candidate"]) {
    const control = $(name),
      current = control.value;
    control.replaceChildren(
      new Option(
        ids.length
          ? "Select report · " + ids.length + " saved"
          : "No saved reports",
        "",
      ),
      ...entries.map(
        ({ id, kind, at }) =>
          new Option(
            kind +
              " · " +
              (at ? new Date(at).toLocaleString() + " · " : "") +
              id.slice(0, 8),
            id,
          ),
      ),
    );
    if (ids.includes(current)) control.value = current;
  }
  $("compare").disabled = ids.length < 2;
}
action("reload-runs", reports);
const readReport = (id) => api("/api/reports/" + id);
$("reports").onchange = async () => {
  const id = $("reports").value;
  if (id)
    try {
      render({ id, record: await readReport(id) });
    } catch (e) {
      showError(e);
    }
};
action("compare", async () => {
  $("differences").replaceChildren();
  $("match").textContent = "";
  const ids = [$("base").value, $("candidate").value];
  if (!ids.every(Boolean) || ids[0] === ids[1])
    throw Error("Choose two different reports.");
  const [a, b] = await Promise.all(ids.map(readReport));
  const kindA = a.report.kind || a.report.tool;
  const kindB = b.report.kind || b.report.tool;
  if (kindA !== kindB || a.engine !== b.engine || a.kind !== b.kind)
    throw Error("Choose the same analysis and software version.");
  if (
    a.kind === "benchmark" &&
    [
      "model_id",
      "model",
      "timeout_s",
      "concurrency",
      "workload",
      "requested",
      "os",
      "arch",
    ].some((k) => a.report[k] !== b.report[k])
  )
    throw Error(
      "Target, runtime or benchmark settings differ. Use matching runs.",
    );
  const right = new Map(numbers(b.report));
  const delta = numbers(a.report)
    .filter(([k]) => right.has(k))
    .map(([k, v]) => [
      k,
      pretty(v),
      pretty(right.get(k)),
      pretty(right.get(k) - v),
    ]);
  $("match").textContent =
    kindA +
    " · " +
    (a.input_sha256 === b.input_sha256
      ? "Identical inputs"
      : "Different input hashes. Changes may reflect different datasets or settings.") +
    (delta.length ? "" : " No shared numeric metrics.");
  table("differences", [
    ["Metric", "Baseline", "Candidate", "Change"],
    ...delta,
  ]);
});
async function doctor() {
  const d = await api("/api/doctor");
  metrics("machine", d);
  $("runtime").textContent = [
    d.os + " / " + d.arch,
    d.acceleration,
    d.analyses.length + " analyses · v" + d.version,
  ].join("\n");
}
action("check", async () => {
  $("health").textContent = "Checking…";
  try {
    const r = await api("/api/health");
    $("health").textContent =
      "Mock · " +
      r.mock +
      "\nLocal · " +
      r.local +
      "\nPolicy · " +
      r.policy +
      "\nCloud · " +
      r.remote_probe;
  } catch (e) {
    $("health").textContent = "Check failed";
    throw e;
  }
});
$("abort").onclick = () => controller?.abort();
action("measure", async () => {
  const runs = +$("runs").value;
  if (!(Number.isInteger(runs) && runs >= 1 && runs <= 20))
    throw Error("Use 1–20 requests.");
  controller = new AbortController();
  $("abort").hidden = false;
  $("benchout").textContent = "Timing " + runs + " requests…";
  $("meters").replaceChildren();
  try {
    const v = await api(
      "/api/benchmark",
      { model: $("target").value, runs, save: $("keepBench").checked },
      "POST",
      controller.signal,
    );
    if (v.report_id) await reports();
    metrics("meters", {
      median_ms: v.median_ms,
      p95_ms: v.p95_ms,
      requests_per_second: v.requests_per_second,
      error_rate: v.error_rate,
    });
    $("benchout").textContent = JSON.stringify(v, null, 2);
  } catch (e) {
    $("benchout").textContent =
      e.name === "AbortError"
        ? "Stopped waiting. A request already sent may finish."
        : "Run failed.";
    if (e.name !== "AbortError") throw e;
  } finally {
    $("abort").hidden = true;
    controller = null;
  }
});

$("caseSample").onclick = () => {
  $("cases").value = ["Hello", "Ready"]
    .map((prompt) =>
      JSON.stringify({ prompt, expected: "Mock echo · " + prompt }),
    )
    .join("\n");
};
action("grade", async () => {
  $("graded").textContent = "Running cases…";
  $("grades").replaceChildren();
  try {
    const result = await api("/api/evaluate", {
      model: $("evalmodel").value,
      text: $("cases").value,
      save: $("saveeval").checked,
    });
    const report = result.record?.report || result;
    metrics("grades", {
      cases: report.cases,
      exact_rate: report.exact_rate,
      folded_rate: report.trimmed_lowercase_rate,
    });
    $("graded").textContent = JSON.stringify(report.outcomes, null, 2);
    if (result.record) await reports();
  } catch (e) {
    $("graded").textContent = "Evaluation stopped.";
    throw e;
  }
});

// --- Local Model Registry & Native Runtime (Models Tab) ---

function formatBytes(n) {
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return n + " B";
  if (n < 1048576) return (n / 1024).toFixed(1) + " KiB";
  if (n < 1073741824) return (n / 1048576).toFixed(2) + " MiB";
  return (n / 1073741824).toFixed(2) + " GiB";
}

function resetInspector() {
  $("inspector-name").textContent = "None selected";
  $("inspector-empty").hidden = false;
  $("inspector-body").hidden = true;
  $("inspector-details").replaceChildren();
  $("inspector-params").textContent = "";
  $("inspector-modelfile").textContent = "";
}

async function inspectModel(name) {
  const info = await api("/api/show", { model: name });
  $("inspector-name").textContent = name;
  $("inspector-empty").hidden = true;
  $("inspector-body").hidden = false;
  const detailsBox = $("inspector-details");
  detailsBox.replaceChildren();
  const entry = info.entry || {};
  const details = info.details || {};
  const pairs = [
    ["Kind", entry.kind || details.format || "—"],
    ["Architecture", entry.architecture || details.family || "—"],
    ["Quantization", entry.quant || details.quantization_level || "—"],
    ["Size", formatBytes(entry.size_bytes ?? details.size)],
    ["SHA-256", (entry.sha256 || "").slice(0, 12) || "—"],
    ["Created", entry.created_at || "—"],
  ];
  for (const [k, v] of pairs) {
    const d = document.createElement("div");
    const lbl = document.createElement("small");
    lbl.textContent = k;
    const val = document.createElement("strong");
    val.textContent = v;
    d.append(lbl, val);
    detailsBox.append(d);
  }
  $("inspector-params").textContent =
    typeof info.parameters === "string"
      ? info.parameters || "(default)"
      : JSON.stringify(info.parameters ?? {}, null, 2);
  $("inspector-modelfile").textContent = info.modelfile || "(none)";
}

function populateModelSelect(id, list, emptyLabel) {
  const sel = $(id);
  const prev = sel.value;
  sel.replaceChildren();
  if (!list.length) {
    const opt = new Option(emptyLabel, "");
    opt.disabled = true;
    opt.selected = true;
    sel.append(opt);
    return;
  }
  for (const m of list) {
    const name = m.name || m.model || "";
    const kind = m.details?.format || m.kind || "model";
    const quant = m.details?.quantization_level || m.quant || "";
    sel.add(new Option(name + " · " + kind + (quant ? " (" + quant + ")" : ""), name));
  }
  if (list.some((m) => (m.name || m.model) === prev)) sel.value = prev;
}

async function loadModels(silent = false) {
  let data;
  try {
    data = await api("/api/tags");
  } catch (err) {
    if (silent) return;
    throw err;
  }
  const list = Array.isArray(data?.models) ? data.models : [];
  $("models-count").textContent =
    list.length + (list.length === 1 ? " model" : " models");
  const tbody = $("models-tbody");
  tbody.replaceChildren();
  for (const m of list) {
    const name = m.name || m.model || "unknown";
    const kind = m.details?.format || m.kind || "—";
    const arch = m.details?.family || m.architecture || "—";
    const quant = m.details?.quantization_level || m.quant || "—";
    const size = formatBytes(m.size ?? m.size_bytes);
    const sha =
      (m.digest || m.sha256 || "").replace(/^sha256:/, "").slice(0, 12) || "—";
    const tr = tbody.insertRow();
    for (const cell of [name, kind, arch, quant, size, sha]) {
      tr.insertCell().textContent = cell;
    }
    const actionsTd = tr.insertCell();
    const group = document.createElement("div");
    group.className = "btn-group";

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "plain sm";
    selectBtn.textContent = "Select";
    selectBtn.addEventListener("click", () => {
      $("native-model").value = name;
      $("native-prompt").focus();
    });

    const showBtn = document.createElement("button");
    showBtn.type = "button";
    showBtn.className = "plain sm";
    showBtn.textContent = "Show";
    showBtn.addEventListener("click", async () => {
      $("error").hidden = true;
      showBtn.disabled = true;
      try {
        await inspectModel(name);
      } catch (err) {
        showError(err);
      } finally {
        showBtn.disabled = false;
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "plain sm";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", async () => {
      if (!confirm("Delete local model '" + name + "'?")) return;
      $("error").hidden = true;
      delBtn.disabled = true;
      try {
        await api("/api/delete", { model: name }, "DELETE");
        if ($("inspector-name").textContent === name) resetInspector();
        await refresh();
      } catch (err) {
        showError(err);
      } finally {
        delBtn.disabled = false;
      }
    });

    group.append(selectBtn, showBtn, delBtn);
    actionsTd.append(group);
  }
  $("models-empty").textContent = list.length
    ? ""
    : "No local models registered yet. Import a GGUF file below or train a TinyGPT model in Trainer.";
  populateModelSelect("native-model", list, "No local models registered");
  populateModelSelect("alias-from", list, "No base models available");
}

action("models-reload", () => loadModels(false));

action(
  "import-gguf-form",
  async () => {
    const path = $("gguf-path").value.trim();
    const name = $("gguf-name").value.trim();
    const system = $("gguf-system").value.trim();
    if (!path || !name) throw Error("Enter both a GGUF file path and a model name.");
    $("gguf-status").textContent = "Importing GGUF…";
    await api("/api/models/import", {
      path,
      name,
      ...(system ? { system } : {}),
    });
    $("gguf-status").textContent = "Imported " + name + ".";
    await refresh();
    $("native-model").value = name;
  },
  "submit",
);

action(
  "alias-form",
  async () => {
    const model = $("alias-name").value.trim();
    const from = $("alias-from").value;
    const system = $("alias-system").value.trim();
    const tempRaw = $("alias-temp").value.trim();
    if (!model) throw Error("Enter a new alias name.");
    if (!from) throw Error("Choose a base model.");
    let parameters;
    if (tempRaw !== "") {
      const temperature = Number(tempRaw);
      if (!Number.isFinite(temperature) || temperature < 0 || temperature > 2)
        throw Error("Temperature must be between 0 and 2.");
      parameters = { temperature };
    }
    $("alias-status").textContent = "Creating alias…";
    await api("/api/create", {
      model,
      from,
      ...(system ? { system } : {}),
      ...(parameters ? { parameters } : {}),
    });
    $("alias-status").textContent = "Created alias " + model + ".";
    await refresh();
    $("native-model").value = model;
  },
  "submit",
);

async function streamNativeChat(model, prompt, start) {
  const r = await fetch("/api/chat", {
    method: "POST",
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      stream: true,
    }),
  });
  if (!r.ok) {
    const v = await r.json().catch(() => null);
    throw Error(
      v?.error?.message ||
        "Native chat failed (" + r.status + "). Check model selection and input.",
    );
  }
  const reader = r.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "",
    out = "",
    ttft = null,
    streamPieces = 0,
    evalCount = null,
    doneReason = null;
  $("native-output").textContent = "";

  const handleLine = (rawLine) => {
    const line = rawLine.replace(/\r$/, "").trim();
    if (!line) return;
    let chunk;
    try {
      chunk = JSON.parse(line);
    } catch {
      return;
    }
    const piece = chunk?.message?.content ?? chunk?.response ?? "";
    if (typeof piece === "string" && piece.length > 0) {
      if (ttft === null) ttft = performance.now() - start;
      streamPieces += 1;
      out += piece;
      $("native-output").textContent = out;
    }
    if (chunk?.done) {
      if (Number.isFinite(chunk.eval_count)) evalCount = chunk.eval_count;
      if (chunk.done_reason) doneReason = chunk.done_reason;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) !== -1) {
      handleLine(buf.slice(0, nl));
      buf = buf.slice(nl + 1);
    }
  }
  buf += decoder.decode();
  if (buf.trim()) handleLine(buf);

  if (!out) $("native-output").textContent = "(empty response)";
  const elapsedMs = performance.now() - start;
  const tokCount = Number.isFinite(evalCount) ? evalCount : streamPieces;
  const tokPerSec =
    tokCount > 0 && elapsedMs > 0
      ? (tokCount / (elapsedMs / 1000)).toFixed(1) + " tok/s"
      : null;
  $("native-stats").textContent = [
    model,
    "NDJSON",
    ttft !== null ? "TTFT " + ttft.toFixed(0) + " ms" : null,
    tokCount + " tok",
    tokPerSec,
    elapsedMs.toFixed(0) + " ms total",
    doneReason ? "stop: " + doneReason : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

action(
  "native-chat-form",
  async () => {
    const model = $("native-model").value;
    const prompt = $("native-prompt").value;
    const stream = $("native-stream").checked;
    if (!model) throw Error("Select or import a local model first.");
    if (!prompt.trim()) throw Error("Enter a prompt before sending.");
    const start = performance.now();
    $("native-output").textContent = "Running…";
    $("native-stats").textContent = "";
    try {
      if (stream) {
        await streamNativeChat(model, prompt, start);
        return;
      }
      const res = await api("/api/chat", {
        model,
        messages: [{ role: "user", content: prompt }],
        stream: false,
      });
      const elapsedMs = performance.now() - start;
      const content = res?.message?.content ?? res?.response ?? "";
      $("native-output").textContent = content || "(empty response)";
      const evalCount = res?.eval_count;
      const tokPerSec =
        Number.isFinite(evalCount) && evalCount > 0 && elapsedMs > 0
          ? (evalCount / (elapsedMs / 1000)).toFixed(1) + " tok/s"
          : null;
      $("native-stats").textContent = [
        model,
        Number.isFinite(evalCount) ? evalCount + " tok" : null,
        tokPerSec,
        elapsedMs.toFixed(0) + " ms",
      ]
        .filter(Boolean)
        .join(" · ");
    } catch (e) {
      $("native-output").textContent = "Chat failed";
      throw e;
    }
  },
  "submit",
);

$("native-prompt").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") $("native-send").click();
});

// --- Neural Network Training Studio (Trainer Tab) ---

const TRAIN_SAMPLE_GPT = [
  "NeuralForge runs local models without cloud dependencies.",
  "Small transformers learn character patterns, rhythm, and syntax directly on CPU.",
  "Attention heads attend backward across causal tokens inside each block.",
  "Layer normalization stabilizes residual streams before feed-forward projections.",
  "AdamW updates weights with cosine learning rate decay and gradient clipping.",
  "NeuralForge runs local models without cloud dependencies.",
  "Small transformers learn character patterns, rhythm, and syntax directly on CPU.",
  "Attention heads attend backward across causal tokens inside each block.",
  "Layer normalization stabilizes residual streams before feed-forward projections.",
  "AdamW updates weights with cosine learning rate decay and gradient clipping.",
].join("\n");

const TRAIN_SAMPLE_MLP = [
  [-0.9, -0.8, 0], [-0.7, -0.9, 0], [-0.6, -0.5, 0], [-0.4, -0.8, 0],
  [-0.8, -0.3, 0], [-0.3, -0.6, 0], [-0.5, -0.2, 0], [-0.2, -0.4, 0],
  [0.9, 0.8, 0], [0.7, 0.9, 0], [0.6, 0.5, 0], [0.4, 0.8, 0],
  [0.8, 0.3, 0], [0.3, 0.6, 0], [0.5, 0.2, 0], [0.2, 0.4, 0],
  [-0.9, 0.8, 1], [-0.7, 0.9, 1], [-0.6, 0.5, 1], [-0.4, 0.8, 1],
  [-0.8, 0.3, 1], [-0.3, 0.6, 1], [-0.5, 0.2, 1], [-0.2, 0.4, 1],
  [0.9, -0.8, 1], [0.7, -0.9, 1], [0.6, -0.5, 1], [0.4, -0.8, 1],
  [0.8, -0.3, 1], [0.3, -0.6, 1], [0.5, -0.2, 1], [0.2, -0.4, 1],
]
  .map(([x1, x2, y]) => JSON.stringify({ x: [x1, x2], y }))
  .join("\n");

function syncTrainArchUi() {
  const isGpt = $("train-arch").value === "gpt";
  $("train-heads").disabled = !isGpt;
  $("train-block").disabled = !isGpt;
  $("train-save-as").disabled = !isGpt;
  $("train-text").placeholder = isGpt
    ? "Paste a UTF-8 text corpus for TinyGPT next-token training…"
    : 'Paste JSONL rows like {"x":[0.8,-0.7],"y":1} for MLP training…';
}
$("train-arch").addEventListener("change", syncTrainArchUi);
syncTrainArchUi();

$("train-sample").addEventListener("click", () => {
  $("train-text").value =
    $("train-arch").value === "gpt" ? TRAIN_SAMPLE_GPT : TRAIN_SAMPLE_MLP;
});

function formatTrainJson(res) {
  if (!res || typeof res !== "object") return JSON.stringify(res, null, 2);
  const copy = { ...res };
  if (copy.checkpoint && typeof copy.checkpoint === "object") {
    copy.checkpoint = {
      format: copy.checkpoint.format ?? "checkpoint",
      vocab_size: Array.isArray(copy.checkpoint.vocab)
        ? copy.checkpoint.vocab.length
        : undefined,
      weights: "[omitted from preview]",
    };
  }
  return JSON.stringify(copy, null, 2);
}

action("train-run", async () => {
  const arch = $("train-arch").value;
  const text = $("train-text").value;
  if (!text.trim()) throw Error("Provide training text or load a sample first.");

  const steps = Number($("train-steps").value);
  const lr = Number($("train-lr").value);
  const layers = Number($("train-layers").value);
  const dim = Number($("train-dim").value);
  const heads = Number($("train-heads").value);
  const block = Number($("train-block").value);
  const saveAs = $("train-save-as").value.trim();

  if (!Number.isInteger(steps) || steps < 1 || steps > 2000)
    throw Error("Steps must be an integer between 1 and 2000.");
  if (!Number.isFinite(lr) || lr <= 0 || lr > 1)
    throw Error("Learning rate must be > 0 and <= 1.");
  if (!Number.isInteger(layers) || layers < 1 || layers > 6)
    throw Error("Layers must be an integer between 1 and 6.");

  let config;
  if (arch === "gpt") {
    if (!Number.isInteger(dim) || dim < 16 || dim > 256)
      throw Error("TinyGPT hidden dim must be an integer between 16 and 256.");
    if (!Number.isInteger(heads) || heads < 1 || heads > 8)
      throw Error("Attention heads must be an integer between 1 and 8.");
    if (dim % heads !== 0)
      throw Error("Hidden dim must be divisible by attention heads.");
    if (!Number.isInteger(block) || block < 8 || block > 256)
      throw Error("Block size must be an integer between 8 and 256.");
    config = { dim, layers, heads, block_size: block, steps, lr };
  } else {
    if (!Number.isInteger(dim) || dim < 4 || dim > 256)
      throw Error("MLP hidden dim must be an integer between 4 and 256.");
    config = {
      hidden_dims: Array.from({ length: Math.min(4, layers) }, () => dim),
      activation: "gelu",
      task: "classification",
      steps,
      lr,
    };
  }

  const btn = $("train-run");
  const prevLabel = btn.textContent;
  btn.textContent = "Training…";
  $("train-status").textContent = "Training…";
  $("train-metrics").replaceChildren();
  $("train-chart").replaceChildren();
  $("train-sample-out").textContent = "Running training loop…";

  try {
    const res = await api("/api/train", {
      arch,
      text,
      config,
      ...(arch === "gpt" && saveAs ? { save_as: saveAs } : {}),
    });

    const summary = {};
    if (Number.isFinite(res.final_loss)) summary.final_loss = res.final_loss;
    const valLoss = Number.isFinite(res.best_val_loss)
      ? res.best_val_loss
      : res.final_val_loss;
    if (Number.isFinite(valLoss)) summary.best_val_loss = valLoss;
    if (Number.isFinite(res.perplexity)) summary.perplexity = res.perplexity;
    if (Number.isFinite(res.val_accuracy)) summary.val_accuracy = res.val_accuracy;
    if (Number.isFinite(res.params)) summary.params = res.params;
    if (Number.isFinite(res.tok_per_sec)) summary.tok_per_sec = res.tok_per_sec;
    metrics("train-metrics", Object.keys(summary).length ? summary : res);

    if (Array.isArray(res.trajectory) && res.trajectory.length) {
      drawTrainingChart($("train-chart"), res.trajectory);
      $("train-chart").append(
        makeCaption("Loss curve · " + res.trajectory.length + " logged steps"),
      );
    }

    if (typeof res.sample_output === "string" && res.sample_output.length > 0) {
      $("train-sample-out").textContent = res.sample_output;
    } else if (arch === "mlp") {
      $("train-sample-out").textContent = Number.isFinite(res.val_accuracy)
        ? "MLP validation accuracy: " + (res.val_accuracy * 100).toFixed(1) + "%"
        : "MLP training finished. Inspect Result JSON below.";
    } else {
      $("train-sample-out").textContent = "(no sample output returned)";
    }

    $("train-out").textContent = formatTrainJson(res);
    $("train-status").textContent = res.saved_model
      ? "Saved: " + (res.saved_model.name || saveAs)
      : "Complete";

    if (res.saved_model || (arch === "gpt" && saveAs)) {
      await refresh();
    }
  } catch (e) {
    $("train-status").textContent = "Failed";
    $("train-sample-out").textContent = "Training failed.";
    throw e;
  } finally {
    btn.textContent = prevLabel;
  }
});
