"use strict";
const $ = (id) => document.getElementById(id);
const pages = {
  play: [
    "Playground",
    "Send a request through your local gateway.",
    "M4 4h16v13H9l-5 4z M8 9h8M8 13h4",
  ],
  tools: [
    "Workbench",
    "Analyze up to 256 KiB of text on this device.",
    "M9 3h6M10 3v7L4 20h16l-6-10V3M8 14h8",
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
  config,
  records = [],
  page = "play";
const examples = {
  dataset:
    '{"id":1,"label":"train"}\n{"id":1,"label":"train"}\n{"id":2,"label":null}\n{"id":"3"}',
  context: "A short sample.\nOne more line.\nA short sample.",
  evaluation:
    '{"expected":"Paris","actual":"Paris"}\n{"expected":"Rome","actual":"Milan"}',
  embeddings: "[[1, 2, 3], [1, 2, 4]]",
};
const showError = (e) => {
  $("error").textContent = e.message;
  $("error").hidden = false;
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
async function api(path, body, method = body ? "POST" : "GET") {
  const r = await fetch(path, {
    method,
    headers: {
      Authorization: "Bearer " + key,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  const v = await r.json().catch(() => null);
  if (!r.ok)
    throw Error(
      v?.error?.message ||
        "Request failed (" + r.status + "). Check input size and settings.",
    );
  return v;
}
function explain() {
  $("explain").textContent =
    $("route").value === "mock"
      ? "Mock runs offline. It echoes chat input and creates 32-dimensional byte histograms for testing."
      : "Local sends input to " +
        config.model +
        " at 127.0.0.1:" +
        config.port +
        ". No automatic fallback.";
}
async function refresh() {
  config = await api("/api/config");
  const selected = $("route").value;
  $("route").replaceChildren(new Option("mock  ·  Offline fixture", "mock"));
  if (config.enabled)
    $("route").add(new Option("local  ·  " + config.model, "local"));
  if (selected === "local" && config.enabled) $("route").value = selected;
  explain();
  for (const id of ["port", "timeout", "model", "mode", "policy", "history"])
    $(id).value = config[id];
  $("enabled").checked = config.enabled;
  await reports();
  if (page === "activity") await activity();
}
async function activity() {
  records = await api("/api/usage");
  const stats = $("stats");
  stats.replaceChildren();
  const avg = records.reduce((n, r) => n + r.ms, 0) / records.length;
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
  const tbody = document.querySelector("tbody");
  tbody.replaceChildren();
  for (const r of records.slice().reverse()) {
    const tr = tbody.insertRow();
    for (const cell of [
      new Date(r.at * 1000).toLocaleString(),
      r.model,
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
    $("nav-" + k).classList.toggle("active", k === id);
  }
  $("error").hidden = true;
  if (id === "activity") activity().catch(showError);
}
for (const [id, [title, , path]] of Object.entries(pages)) {
  const b = document.createElement("button");
  b.id = "nav-" + id;
  b.innerHTML =
    '<svg width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" fill="none"><path d="' +
    path +
    '"/></svg>';
  b.append(title);
  b.onclick = () => navigate(id);
  document.querySelector("nav").append(b);
}
document.querySelector("nav").hidden = true;
action(
  "unlock",
  async () => {
    key = $("key").value.trim();
    $("key").value = "";
    await refresh();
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
action("run", async () => {
  const text = $("prompt").value,
    model = $("route").value,
    op = $("operation").value;
  if (!text.trim()) throw Error("Enter text before running.");
  const start = performance.now();
  $("blank").hidden = true;
  $("answer").textContent = "Running…";
  $("timing").textContent = "";
  try {
    const v = await api(
      "/v1/" + op,
      op === "embeddings"
        ? { model, input: text, encoding_format: "float" }
        : { model, messages: [{ role: "user", content: text }] },
    );
    $("answer").textContent =
      op === "embeddings"
        ? JSON.stringify(v.data[0].embedding, null, 2)
        : v.choices[0].message.content;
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
$("kind").onchange = () => {
  $("source").placeholder = examples[$("kind").value];
};
$("kind").onchange();
$("sample").onclick = () => {
  $("source").value = examples[$("kind").value];
};
action("analyze", async () => {
  $("report").textContent = JSON.stringify(
    await api("/api/analyze", {
      kind: $("kind").value,
      text: $("source").value,
      save: $("persist").checked,
    }),
    null,
    2,
  );
  await reports();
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
  $("found").textContent = JSON.stringify(await api("/api/discover"), null, 2);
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

async function reports() {
  const ids = await api("/api/reports");
  $("reports").replaceChildren(
    new Option("Open by content hash (" + ids.length + ")", ""),
    ...ids.map((id) => new Option(id.slice(0, 20) + "…", id)),
  );
}
$("reports").onchange = async () => {
  if ($("reports").value)
    try {
      $("report").textContent = JSON.stringify(
        await api("/api/reports/" + $("reports").value),
        null,
        2,
      );
    } catch (e) {
      showError(e);
    }
};
