"""Per-turn metrics and plots for a run.

  uv run python analyze.py runs/base-20261211-120000

Writes metrics.csv and metrics.png into the run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from pathlib import Path

NGRAM = 3
LOOKBACK = 5  # compare each turn with the same agent's previous LOOKBACK turns


def ngrams(text: str) -> set:
    words = text.lower().split()
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def compute(turns: list[dict]) -> list[dict]:
    history: dict[str, list[set]] = {"A": [], "B": []}
    rows = []
    for t in turns:
        text = t["text"]
        words = text.lower().split()
        raw = text.encode()
        grams = ngrams(text)
        prev = history[t["agent"]][-LOOKBACK:]
        overlap = max((len(grams & p) / len(grams | p) for p in prev if grams | p), default=0.0)
        history[t["agent"]].append(grams)
        rows.append(
            {
                "turn": t["turn"],
                "agent": t["agent"],
                "chars": len(text),
                "new_tokens": t["new_tokens"],
                "context_tokens": t["context_tokens"],
                "type_token_ratio": len(set(words)) / len(words) if words else 0.0,
                "zlib_ratio": len(zlib.compress(raw)) / len(raw) if raw else 0.0,
                "self_overlap": overlap,  # high = repeating its own recent turns
                "truncated": int(t["finish_reason"] == "length"),
                "empty": int(t["empty"]),
                "compacted": int(t["compacted"]),
            }
        )
    return rows


def plot(rows: list[dict], compactions: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = ["context_tokens", "new_tokens", "type_token_ratio", "zlib_ratio", "self_overlap"]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.4 * len(panels)), sharex=True)
    colors = {"A": "#2a78d6", "B": "#eb6834"}
    for ax, key in zip(axes, panels):
        for agent, color in colors.items():
            sel = [r for r in rows if r["agent"] == agent]
            ax.plot([r["turn"] for r in sel], [r[key] for r in sel], color=color, lw=0.9, label=agent)
        for c in compactions:
            ax.axvline(c["turn"], color=colors[c["agent"]], alpha=0.25, lw=0.8, ls="--")
        ax.set_ylabel(key)
        ax.grid(alpha=0.2)
    axes[0].legend(title="agent (dashed = compaction)", loc="upper right", ncol=2)
    axes[-1].set_xlabel("turn")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    turns = read_jsonl(run_dir / "turns.jsonl")
    compactions = read_jsonl(run_dir / "compactions.jsonl")
    if not turns:
        raise SystemExit(f"no turns in {run_dir}")
    rows = compute(turns)
    with (run_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, compactions, run_dir / "metrics.png")

    seconds = sum(t["seconds"] for t in turns)
    tokens = sum(t["new_tokens"] for t in turns)
    size = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
    print(f"turns: {len(turns)}   compactions: {len(compactions)}")
    print(f"generated tokens: {tokens}   {tokens / seconds:.1f} tok/s while generating")
    print(f"mean seconds/turn: {seconds / len(turns):.2f}   run dir size: {size / 1e6:.2f} MB")
    print(f"truncated turns: {sum(r['truncated'] for r in rows)}   empty turns: {sum(r['empty'] for r in rows)}")
    cut = sum(c.get("summary_finish_reason") == "length" for c in compactions)
    print(f"summaries cut off at summary_max_tokens: {cut} of {len(compactions)}")
    print(f"wrote {run_dir / 'metrics.csv'} and {run_dir / 'metrics.png'}")


if __name__ == "__main__":
    main()
