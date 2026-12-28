const block = document.querySelector("#commands");
const tip = document.querySelector("#tip");
const copy = document.querySelector("#copy");
const modes = {
  gui: ["gui", tip.textContent],
  cli: [
    'gateway chat mock "Hello"',
    "The mock returns your text as an echo. This command does not start a server or call a model.",
  ],
  data: [
    "analyze dataset examples/records.jsonl",
    "Look for four rows, one duplicate, one null label and a change in the type of id.",
  ],
};
const base = block.textContent.split(" -- gui")[0];
const buttons = document.querySelectorAll("[data-mode]");
for (const btn of buttons)
  btn.onclick = () => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b === btn));
    const [cmd, description] = modes[btn.dataset.mode];
    block.textContent = base + " -- " + cmd;
    tip.textContent = description;
    copy.textContent = "Copy commands";
  };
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
