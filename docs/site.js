const block = document.querySelector("#commands");
const tip = document.querySelector("#tip");
const copy = document.querySelector("#copy");
const repoCmds = `git clone https://github.com/aaryamanshrivastav0106/NeuralForge.git
cd NeuralForge
cargo build --release --locked`;

const modes = {
  gui: [
    `${repoCmds}\n.\\target\\release\\neuralforge.exe gui`,
    "Open http://127.0.0.1:8080/ and paste the session key printed in your terminal. Press Ctrl+C to stop.",
  ],
  ollama: [
    `${repoCmds}\n.\\target\\release\\neuralforge.exe model import .\\model.gguf --name llama-local\n.\\target\\release\\neuralforge.exe run llama-local "Explain RMSNorm"`,
    "Pure-Rust GGUF v2/v3 transformer inference (RMSNorm, RoPE, GQA, SwiGLU, KV cache) plus Ollama-compatible /api/tags, /api/chat, /api/generate, and /api/embed.",
  ],
  train: [
    `${repoCmds}\n.\\target\\release\\neuralforge.exe train gpt .\\corpus.txt --steps 200 --save-as my-gpt\n.\\target\\release\\neuralforge.exe run my-gpt "Once upon"`,
    "Trains a real causal Transformer (TinyGPT) with analytical backprop + AdamW on CPU, registers it locally, and generates text right away.",
  ],
  cli: [
    `${repoCmds}\n.\\target\\release\\neuralforge.exe analyze dataset examples\\records.jsonl\n.\\target\\release\\neuralforge.exe gateway evaluate mock examples\\cases.jsonl --save`,
    "Run any of the 37 offline tools or batch evaluations from the terminal without starting a server.",
  ],
  colab: [
    "1. Upload colab/NeuralForge_GPU_Server.ipynb to Google Colab (T4 / L4 / A100)\n2. Run Cells 1-3 + cloudflared tunnel\n3. Bridge to 127.0.0.1:11434 and run:\n.\\target\\release\\neuralforge.exe gateway local qwen-14b --port 11434",
    "Auto-detects Colab VRAM and serves the largest quantized GGUF model via an OpenAI-compatible loopback endpoint.",
  ],
};

const buttons = document.querySelectorAll("[data-mode]");
for (const btn of buttons) {
  btn.onclick = () => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b === btn));
    const [cmd, description] = modes[btn.dataset.mode];
    block.textContent = cmd;
    tip.textContent = description;
    copy.textContent = "Copy commands";
  };
}
if (modes.gui) {
  block.textContent = modes.gui[0];
}

copy.onclick = async () => {
  try {
    await navigator.clipboard.writeText(block.textContent);
    copy.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(block);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    copy.textContent = "Press Ctrl+C";
  }
};

const tools = [
  ["dataset", "data", "Duplicates, nulls, and JSONL schema drift"],
  ["split", "data", "Deterministic SHA-256 80/10/10 dataset split"],
  ["dedup", "data", "Exact & MinHash Jaccard near-duplicate clustering"],
  ["contamination", "data", "Train vs eval n-gram & near-match leakage"],
  ["retrieval", "data", "Hit@K, MRR, Precision, Recall, and nDCG"],
  ["fusion", "data", "Reciprocal Rank Fusion across search lists"],
  ["bm25", "data", "In-memory Okapi BM25 ranking & retrieval metrics"],
  ["rag-eval", "data", "Offline lexical grounding, relevance & redundancy"],
  ["pii-safety", "data", "PII, secret prefix, Luhn & prompt-injection scan"],
  ["manifest", "data", "Disabled extension manifest & permission check"],
  ["evaluation", "eval", "Exact-match JSONL scoring"],
  ["classification", "eval", "Confusion matrix, macro & weighted precision/F1"],
  ["regression", "eval", "MAE, RMSE, and R-squared regression audit"],
  ["prompt-suite", "eval", "Multi-model exact/folded head-to-head wins"],
  ["prompt-diff", "eval", "Assertion rubric comparison & regression IDs"],
  ["text-metrics", "eval", "BLEU-1..4, ROUGE-1/2/L, Jaccard & Levenshtein"],
  ["json-schema", "eval", "Strict bounded JSON Schema output validation"],
  ["calibration", "eval", "ECE, MCE, Brier score, log loss & reliability bins"],
  ["roc-pr", "eval", "AUROC, PR-AUC, F1 & Youden threshold sweeps"],
  ["significance", "eval", "Exact McNemar's test & paired bootstrap CI"],
  ["context", "text", "Word counts & repeated-line inspection"],
  ["tokenizer", "text", "cl100k_base & o200k_base token budget check"],
  ["text-stats", "text", "Entropy, TTR, Unicode scripts & token deltas"],
  ["chunking", "text", "Fixed/sentence/paragraph chunking with tiktoken"],
  ["embeddings", "text", "Cosine similarity between vector pairs"],
  ["neighbors", "text", "Top-k cosine nearest neighbors"],
  ["embedding-diff", "text", "Before/after vector cosine drift percentiles"],
  ["cluster", "text", "Deterministic bounded k-means clustering"],
  ["training", "ops", "Loss replay, EMA, slope & overfitting detection"],
  ["distill", "ops", "Teacher/student overlap & triple deduplication"],
  ["hpo", "ops", "Trial ranking, parameter correlations & Pareto"],
  ["vram", "ops", "Weights, GQA KV cache & activation memory"],
  ["lora", "ops", "LoRA/QLoRA trainable params & rank sweep"],
  ["scaling", "ops", "Chinchilla 6ND / 20N compute & GPU hour estimates"],
  ["quant-compare", "ops", "F32 through Q2_K memory & bandwidth matrix"],
  ["trace", "ops", "Span p50/p95/p99 latency, orphans & cycle checks"],
  ["pipeline", "ops", "Ordered multi-step analysis up to 8 checks"],
];

const grid = document.querySelector("#tool-grid");
if (grid) {
  for (const [id, cat, desc] of tools) {
    const card = document.createElement("div");
    card.className = "tool-card";
    card.dataset.cat = cat;
    const top = document.createElement("div");
    top.className = "tool-top";
    const name = document.createElement("strong");
    name.textContent = id;
    const badge = document.createElement("span");
    badge.className = "tool-badge";
    badge.textContent = cat.toUpperCase();
    top.append(name, badge);
    const p = document.createElement("p");
    p.textContent = desc;
    const cmd = document.createElement("code");
    cmd.textContent = `neuralforge analyze ${id} <file>`;
    card.append(top, p, cmd);
    grid.append(card);
  }
  const filterBtns = document.querySelectorAll(".filter");
  for (const btn of filterBtns) {
    btn.onclick = () => {
      for (const b of filterBtns) b.classList.toggle("active", b === btn);
      const cat = btn.dataset.cat;
      for (const card of grid.children) {
        card.hidden = cat !== "all" && card.dataset.cat !== cat;
      }
    };
  }
}
