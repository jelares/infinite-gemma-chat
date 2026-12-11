"""Live viewer for runs: a local web page that follows a conversation as it is written.

  uv run python viewer.py            # then open http://127.0.0.1:8765
  uv run python viewer.py --port 9000 --runs-dir runs

Reads turns.jsonl / compactions.jsonl; never writes. Standard library only.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

RUNS_DIR = Path("runs")


def read_from(path: Path, offset: int) -> tuple[list[dict], int]:
    """Parse complete JSONL lines starting at byte `offset`; return (records, new offset)."""
    if not path.exists():
        return [], 0
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1  # ignore a line still being written
    records = []
    for line in data[:end].splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records, offset + end


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json", status)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/runs":
            runs = [p for p in RUNS_DIR.iterdir() if (p / "turns.jsonl").exists()] if RUNS_DIR.exists() else []
            runs.sort(key=lambda p: (p / "turns.jsonl").stat().st_mtime, reverse=True)
            self._json([p.name for p in runs])
        elif url.path == "/api/run":
            name = query.get("name", [""])[0]
            run_dir = RUNS_DIR / name
            if not name or Path(name).name != name or not run_dir.is_dir():
                return self._json({"error": "unknown run"}, 404)
            t_off = int(query.get("turns_offset", ["0"])[0])
            c_off = int(query.get("comp_offset", ["0"])[0])
            turns, t_off2 = read_from(run_dir / "turns.jsonl", t_off)
            comps, c_off2 = read_from(run_dir / "compactions.jsonl", c_off)
            out = {"turns": turns, "compactions": comps, "turns_offset": t_off2, "comp_offset": c_off2}
            if t_off == 0 and (run_dir / "config.yaml").exists():
                out["config"] = yaml.safe_load((run_dir / "config.yaml").read_text())
            self._json(out)
        else:
            self._json({"error": "not found"}, 404)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>infinite-gemma-chat</title>
<style>
  :root {
    --bg: #f6f5f2; --panel: #ffffff; --text: #1d1d1f; --muted: #6b6b70; --line: #e2e0da;
    --a: #2a6fd6; --a-bg: #eef4fd; --b: #c9541f; --b-bg: #fdf1ea; --note: #7a6a1a; --note-bg: #fbf6dc;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #151517; --panel: #1e1e21; --text: #e9e9ec; --muted: #9a9aa2; --line: #303035;
      --a: #7fb0f5; --a-bg: #1b2636; --b: #f0946a; --b-bg: #33221b; --note: #d8c76a; --note-bg: #2c2915;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  header { position: sticky; top: 0; z-index: 2; background: var(--panel); border-bottom: 1px solid var(--line);
           padding: 10px 20px; display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
  header select, header button, header input { font: inherit; color: inherit; background: var(--bg);
           border: 1px solid var(--line); border-radius: 6px; padding: 4px 8px; }
  header input { width: 90px; }
  header button { cursor: pointer; }
  #stats { color: var(--muted); font-size: 13px; font-variant-numeric: tabular-nums; }
  #live { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--muted); margin-right: 6px; }
  #live.on { background: #2fa84f; }
  main { max-width: 980px; margin: 0 auto; padding: 18px 20px 120px; }
  .sys { color: var(--muted); font-size: 13px; border: 1px dashed var(--line); border-radius: 8px;
         padding: 10px 14px; margin-bottom: 16px; white-space: pre-wrap; }
  .turn { max-width: 82%; margin: 12px 0; padding: 10px 14px; border-radius: 10px; border: 1px solid var(--line); }
  .turn.A { background: var(--a-bg); border-left: 4px solid var(--a); margin-right: auto; }
  .turn.B { background: var(--b-bg); border-right: 4px solid var(--b); margin-left: auto; }
  .meta { font-size: 12px; color: var(--muted); margin-bottom: 4px; font-variant-numeric: tabular-nums; }
  .meta b { color: var(--text); }
  .turn.A .meta b { color: var(--a); } .turn.B .meta b { color: var(--b); }
  .flag { border: 1px solid currentColor; border-radius: 4px; padding: 0 5px; margin-left: 6px; font-size: 11px; }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; }
  .text code { font: 13px ui-monospace, Menlo, monospace; background: rgba(127,127,127,.18); padding: 0 3px; border-radius: 3px; }
  details { margin: 6px 0; font-size: 13.5px; }
  details summary { cursor: pointer; color: var(--muted); }
  details .body { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--muted);
                  border-left: 2px solid var(--line); padding: 4px 0 4px 10px; margin-top: 4px; }
  .compaction { margin: 14px auto; max-width: 82%; padding: 8px 14px; border-radius: 8px;
                background: var(--note-bg); color: var(--note); font-size: 13px; border: 1px solid var(--line); }
  .compaction details .body { color: var(--text); }
  #earlier { display: block; margin: 0 auto 14px; font: inherit; padding: 6px 14px; cursor: pointer;
             background: var(--panel); color: inherit; border: 1px solid var(--line); border-radius: 6px; }
  #empty { color: var(--muted); text-align: center; margin-top: 80px; }
</style>
</head>
<body>
<header>
  <select id="run" aria-label="Run"></select>
  <span id="stats"><span id="live"></span><span id="statsText">no run</span></span>
  <label><input type="checkbox" id="follow" checked> Follow latest</label>
  <label><input type="checkbox" id="openThinking"> Expand thinking</label>
  <input id="goto" type="number" min="0" placeholder="turn #" aria-label="Go to turn">
  <button id="latest">Jump to latest</button>
</header>
<main>
  <div id="sys" class="sys" hidden></div>
  <button id="earlier" hidden></button>
  <div id="feed"></div>
  <div id="empty" hidden>No runs yet. Start one with: uv run python -m igc.run --config configs/base.yaml</div>
</main>
<script>
const PAGE_SIZE = 400, POLL_MS = 2000;
const $ = id => document.getElementById(id);
let S = null;  // per-run state

function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
function fmt(s) {
  return esc(s).replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
}
function num(n) { return Number(n).toLocaleString(); }

function compactionNode(c) {
  const el = document.createElement("div");
  el.className = "compaction";
  const ev = c.evicted_turns || [];
  const range = ev.length ? `turns ${ev[0]}–${ev[ev.length - 1]}` : "nothing";
  let html = `Agent ${esc(c.agent)} compacted before turn ${c.turn} (${esc(c.mode)}): evicted ${range}, ` +
             `${num(c.tokens_before)} → ${num(c.tokens_after)} tokens`;
  if (c.summary_finish_reason === "length") html += `<span class="flag">notes cut off</span>`;
  if (c.memory_after) html += `<details><summary>Notes the agent wrote itself</summary><div class="body">${fmt(c.memory_after)}</div></details>`;
  el.innerHTML = html;
  return el;
}

function turnNode(t) {
  const el = document.createElement("div");
  el.className = "turn " + t.agent;
  el.id = "turn-" + t.turn;
  let meta = `<b>${esc(t.agent)}</b> · turn ${t.turn} · context ${num(t.context_tokens)} · ${t.new_tokens} tokens · ${t.seconds}s`;
  if (t.finish_reason === "length") meta += `<span class="flag">cut off at cap</span>`;
  if (t.empty) meta += `<span class="flag">empty</span>`;
  let html = `<div class="meta">${meta}</div>`;
  if (t.thinking) {
    const open = $("openThinking").checked ? " open" : "";
    html += `<details class="thinking"${open}><summary>Thinking</summary><div class="body">${fmt(t.thinking)}</div></details>`;
  }
  html += `<div class="text">${t.empty ? "<em>(empty generation)</em>" : fmt(t.text)}</div>`;
  el.innerHTML = html;
  return el;
}

function nodesFor(t) {
  const out = (S.compByTurn[t.turn] || []).map(compactionNode);
  out.push(turnNode(t));
  return out;
}

function renderEarlierButton() {
  const btn = $("earlier");
  btn.hidden = S.first === 0;
  btn.textContent = `Show ${Math.min(PAGE_SIZE, S.first)} earlier turns (${S.first} hidden)`;
}

function showEarlier(upTo) {
  const start = Math.max(0, upTo === undefined ? S.first - PAGE_SIZE : upTo);
  const frag = document.createDocumentFragment();
  for (let i = start; i < S.first; i++) nodesFor(S.turns[i]).forEach(n => frag.appendChild(n));
  const before = document.documentElement.scrollHeight;
  $("feed").prepend(frag);
  window.scrollBy(0, document.documentElement.scrollHeight - before);
  S.first = start;
  renderEarlierButton();
}

function updateStats() {
  const n = S.turns.length, last = S.turns[n - 1];
  const age = last ? Date.now() / 1000 - last.time : Infinity;
  $("live").className = age < 120 ? "on" : "";
  const comps = Object.values(S.compByTurn).reduce((a, b) => a + b.length, 0);
  const mode = S.config ? `${S.config.context.mode}, budget ${num(S.config.context.budget_tokens)}` : "";
  const ago = !last ? "" : age < 120 ? "running" : `last turn ${age < 7200 ? Math.round(age / 60) + " min" : Math.round(age / 3600) + " h"} ago`;
  $("statsText").textContent = [`${num(n)} turns`, `${comps} compactions`, mode, ago].filter(Boolean).join(" · ");
}

async function poll() {
  if (!S) return;
  const run = S.name;
  let data;
  try {
    const r = await fetch(`/api/run?name=${encodeURIComponent(run)}&turns_offset=${S.tOff}&comp_offset=${S.cOff}`);
    data = await r.json();
  } catch (e) { return; }
  if (!S || S.name !== run || data.error) return;
  const initial = S.tOff === 0;
  S.tOff = data.turns_offset; S.cOff = data.comp_offset;
  if (data.config) {
    S.config = data.config;
    const sys = $("sys");
    sys.hidden = false;
    sys.textContent = `System prompt: ${data.config.system_prompt}\nOpener (given to A): ${data.config.opener}` +
                      `\nThinking: ${data.config.thinking ? "on" : "off"} · seed ${data.config.seed}`;
  }
  for (const c of data.compactions) (S.compByTurn[c.turn] = S.compByTurn[c.turn] || []).push(c);
  if (data.turns.length) {
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 200;
    const from = S.turns.length;
    S.turns.push(...data.turns);
    let start = from;
    if (initial) { S.first = Math.max(0, S.turns.length - PAGE_SIZE); start = S.first; renderEarlierButton(); }
    const frag = document.createDocumentFragment();
    for (let i = start; i < S.turns.length; i++) nodesFor(S.turns[i]).forEach(n => frag.appendChild(n));
    $("feed").appendChild(frag);
    if ($("follow").checked && (initial || atBottom)) window.scrollTo(0, document.documentElement.scrollHeight);
  }
  updateStats();
}

function selectRun(name) {
  S = { name, tOff: 0, cOff: 0, turns: [], compByTurn: {}, first: 0, config: null };
  $("feed").innerHTML = ""; $("sys").hidden = true; $("earlier").hidden = true;
  history.replaceState(null, "", "?run=" + encodeURIComponent(name));
  poll();
}

async function loadRuns() {
  let runs = [];
  try { runs = await (await fetch("/api/runs")).json(); } catch (e) { return; }
  const sel = $("run"), current = sel.value;
  if (runs.join("|") !== [...sel.options].map(o => o.value).join("|")) {
    sel.innerHTML = runs.map(r => `<option>${esc(r)}</option>`).join("");
    if (runs.includes(current)) sel.value = current;
  }
  $("empty").hidden = runs.length > 0;
  if (!S && runs.length) {
    const wanted = new URLSearchParams(location.search).get("run");
    sel.value = runs.includes(wanted) ? wanted : runs[0];
    selectRun(sel.value);
  }
}

$("run").onchange = e => selectRun(e.target.value);
$("earlier").onclick = () => showEarlier();
$("latest").onclick = () => { $("follow").checked = true; window.scrollTo(0, document.documentElement.scrollHeight); };
$("openThinking").onchange = e => document.querySelectorAll("details.thinking").forEach(d => d.open = e.target.checked);
$("goto").onchange = e => {
  if (!S || e.target.value === "") return;
  const turn = Math.max(0, Math.min(S.turns.length - 1, Number(e.target.value)));
  if (turn < S.first) showEarlier(turn);
  $("follow").checked = false;
  const el = $("turn-" + turn);
  if (el) el.scrollIntoView({ block: "start" });
  window.scrollBy(0, -70);
};

loadRuns();
setInterval(loadRuns, 10000);
setInterval(poll, POLL_MS);
</script>
</body>
</html>
"""


def main() -> None:
    global RUNS_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    RUNS_DIR = Path(args.runs_dir)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"viewer: http://127.0.0.1:{args.port}  (runs from {RUNS_DIR.resolve()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
