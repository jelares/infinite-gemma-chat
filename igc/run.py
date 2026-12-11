"""The conversation loop.

  uv run python -m igc.run --config configs/base.yaml
  uv run python -m igc.run --config configs/base.yaml --set context.budget_tokens=8192 --set seed=3
  uv run python -m igc.run --resume runs/base-20261211-120000
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import time
from pathlib import Path

from .compression import maybe_compact
from .config import Config, config_from_dict, load_config
from .context import AgentContext
from .store import RunStore, new_run_dir

OTHER = {"A": "B", "B": "A"}


def turn_seed(base: int, turn: int) -> int:
    return (base * 1_000_003 + turn * 7_919) % (2**31 - 1)


def initial_state(cfg: Config) -> dict:
    agents = {
        name: AgentContext(name, cfg.system_prompt_for(name), cfg.context.memory_header)
        for name in ("A", "B")
    }
    agents["A"].add("user", cfg.opener, turn=-1)
    return {"next_turn": 0, "speaker": "A", "agents": agents}


def run_loop(cfg: Config, model, store: RunStore, state: dict, should_stop=lambda: False) -> str:
    """Run until a stop condition. Returns the stop reason."""
    agents: dict[str, AgentContext] = state["agents"]
    started = time.time()
    while True:
        turn, name = state["next_turn"], state["speaker"]
        if should_stop():
            return "interrupted"
        if cfg.stop.max_turns is not None and turn >= cfg.stop.max_turns:
            return "max_turns"
        if cfg.stop.max_hours is not None and time.time() - started >= cfg.stop.max_hours * 3600:
            return "max_hours"

        ctx, other = agents[name], agents[OTHER[name]]
        seed = turn_seed(cfg.seed, turn)

        compaction = maybe_compact(ctx, model, cfg, turn, seed)
        if compaction:
            model.drop_cache(name)

        context_tokens = model.count_tokens(ctx.render(), thinking=cfg.thinking)
        if context_tokens + cfg.sampling.max_new_tokens > cfg.context.budget_tokens:
            return "context_full"

        result = model.generate(
            ctx.render(),
            seed=seed,
            max_new_tokens=cfg.sampling.max_new_tokens,
            thinking=cfg.thinking,
            cache_key=name,
        )
        empty = not result.text
        content = cfg.empty_placeholder if empty else result.text
        ctx.add("assistant", content, turn)
        other.add("user", content, turn)

        if compaction:
            store.append_compaction(compaction)
        store.save_activations(turn, result.activations)
        store.append_turn(
            {
                "turn": turn,
                "agent": name,
                "text": result.text,
                "thinking": result.thinking,
                "empty": empty,
                "context_tokens": context_tokens,
                "new_tokens": result.new_tokens,
                "finish_reason": result.finish_reason,
                "seed": seed,
                "seconds": round(result.seconds, 3),
                "cache_hit": result.cache_hit,
                "compacted": bool(compaction),
                "time": time.time(),
            }
        )
        state["next_turn"], state["speaker"] = turn + 1, OTHER[name]
        store.save_state(
            {
                "next_turn": state["next_turn"],
                "speaker": state["speaker"],
                "agents": {k: v.to_dict() for k, v in agents.items()},
            }
        )
        flag = " [compacted]" if compaction else ""
        preview = content.replace("\n", " ")[:100]
        print(f"{turn:>6} {name} ctx={context_tokens:>6} +{result.new_tokens:<4}{flag} {preview}", flush=True)


def _meta(cfg: Config) -> dict:
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(snapshot_download(cfg.model, local_files_only=True)).name
    except Exception:
        snapshot = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent
        ).stdout.strip() or None
    except OSError:
        commit = None
    return {
        "model": cfg.model,
        "model_snapshot": snapshot,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "git_commit": commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML config for a new run")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. context.mode=none (repeatable)")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue an existing run")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    if args.resume:
        store = RunStore(args.resume)
        data = store.read_config()
        cfg = config_from_dict(data)
        # Only the stop conditions may change on resume.
        for item in args.set:
            if not item.startswith("stop."):
                parser.error("--resume only accepts --set stop.* overrides")
        if args.set:
            from .config import _set_path
            import yaml

            for item in args.set:
                key, _, raw = item.partition("=")
                _set_path(data, key, yaml.safe_load(raw))
            cfg = config_from_dict(data)
        saved = store.load_state()
        state = {
            "next_turn": saved["next_turn"],
            "speaker": saved["speaker"],
            "agents": {k: AgentContext.from_dict(v) for k, v in saved["agents"].items()},
        }
        print(f"resuming {store.dir} at turn {state['next_turn']}")
    else:
        cfg = load_config(args.config, args.set)
        store = RunStore(new_run_dir(args.runs_dir, cfg.run_name))
        store.write_config(cfg.to_dict(), _meta(cfg))
        state = initial_state(cfg)
        print(f"new run: {store.dir}")

    from .model import GemmaModel

    model = GemmaModel(
        cfg.model,
        cfg.sampling,
        activation_layers=cfg.activations.layers,
        per_token=cfg.activations.per_token,
        reuse_kv_cache=cfg.reuse_kv_cache,
    )

    interrupted = False

    def on_sigint(_signum, _frame):
        nonlocal interrupted
        if interrupted:
            raise KeyboardInterrupt
        interrupted = True
        print("\nstopping after this turn (Ctrl-C again to abort now)", flush=True)

    signal.signal(signal.SIGINT, on_sigint)
    reason = run_loop(cfg, model, store, state, should_stop=lambda: interrupted)
    print(f"stopped: {reason} at turn {state['next_turn']}  ({store.dir})")


if __name__ == "__main__":
    main()
