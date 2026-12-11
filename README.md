# infinite-gemma-chat

Two instances of `google/gemma-4-E4B-it` talking to each other far past their context
window, to study where the conversation goes. One set of weights, two separate histories.

## Setup

```sh
uv sync --python 3.12
```

The model is read from the local Hugging Face cache (`local_files_only`); nothing is downloaded.

## Run

```sh
uv run pytest                                            # harness tests, stub model, no weights
uv run python -m igc.run --config configs/smoke.yaml     # 60 turns, tiny budget, several compactions
uv run python -m igc.run --config configs/base.yaml      # runs until Ctrl-C
uv run python -m igc.run --resume runs/<run-dir>         # continue after a stop or crash
uv run python analyze.py runs/<run-dir>                  # metrics.csv + metrics.png
uv run python viewer.py                                  # live viewer at http://127.0.0.1:8765
```

Override any config value from the command line:

```sh
uv run python -m igc.run --config configs/base.yaml --set seed=3 --set context.budget_tokens=8192
uv run python -m igc.run --config configs/base.yaml --set 'system_prompt=You are two poets.' --set run_name=poets
```

Ctrl-C finishes the current turn and exits cleanly. On resume only `stop.*` may be overridden.

## Context strategies (`context.mode`)

| mode | when the speaker's context passes `trigger_fraction` of `budget_tokens` |
|---|---|
| `summarize` | the oldest turns are evicted and the agent writes itself notes that replace them |
| `sliding_window` | the oldest turns are evicted and forgotten |
| `none` | nothing; the run stops with `context_full` when the next turn would not fit |

Eviction removes the oldest turns until the memory block plus the most recent turns fit in
`target_fraction` of the budget. Those recent turns stay verbatim. Each agent compacts
independently, so their memories diverge. The summary prompt is `context.summary_prompt`;
`{max_words}` in it is replaced with a word limit derived from `summary_max_tokens`.

## Output (`runs/<run_name>-<timestamp>/`)

- `turns.jsonl`: every turn, never compacted. This is the ground truth.
- `compactions.jsonl`: evicted turn indices, memory before and after, token counts.
- `state.json`: both agents' current contexts, rewritten each turn (used by `--resume`).
- `config.yaml`, `meta.json`: resolved config, model snapshot, library versions.
- `activations/layer_<L>_mean.f16`: one float16 vector per turn when `activations.layers` is set
  (load with `igc.store.load_mean_activations`). The vector is the mean, over generated tokens,
  of that layer's output at the position predicting each token.

## Notes

- KV caches are kept per agent in RAM and reused only when the new prompt extends the cached
  tokens exactly (Gemma's sliding-window layers cannot be cropped). With `thinking: true` the
  cache is rebuilt every turn, because thinking is not kept in history.
- With `thinking: true`, `sampling.max_new_tokens` covers thinking plus the answer.
- An empty generation is logged as empty and forwarded as `empty_placeholder`.
- Nothing intervenes on loops or degenerate output; `analyze.py` reports `self_overlap` for spotting them.
