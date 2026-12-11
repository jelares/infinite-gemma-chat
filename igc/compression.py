"""Context strategies: what happens when an agent's context fills up.

  summarize       evict the oldest turns and replace them with a self-written memory
  sliding_window  evict the oldest turns, keep nothing (control for plain forgetting)
  none            never evict; the run loop stops when the budget is full

Each agent is compacted independently, just before it speaks.
"""

from __future__ import annotations

from .config import SUMMARY_WORDS_PER_TOKEN, Config
from .context import AgentContext

SUMMARY_SEED_OFFSET = 7_919  # keeps summary sampling distinct from the turn's own seed


def _evict(ctx: AgentContext, model, limit: float) -> list[dict]:
    """Remove the oldest user/assistant pairs until the context (without memory) fits `limit`.

    The final message (the one awaiting a reply) is always kept.
    """
    saved_memory, ctx.memory = ctx.memory, ""
    evicted: list[dict] = []
    try:
        while len(ctx.messages) >= 3 and model.count_tokens(ctx.render()) > limit:
            evicted.extend(ctx.messages[:2])
            del ctx.messages[:2]
    finally:
        ctx.memory = saved_memory
    return evicted


def format_transcript(messages: list[dict]) -> str:
    label = {"assistant": "You", "user": "Other"}
    return "\n\n".join(f"{label[m['role']]}: {m['content']}" for m in messages)


def build_summary_messages(ctx: AgentContext, evicted: list[dict], cfg: Config) -> list[dict]:
    max_words = int(cfg.context.summary_max_tokens * SUMMARY_WORDS_PER_TOKEN)
    body = [
        cfg.context.summary_prompt.replace("{max_words}", str(max_words)),
        f"Earlier notes:\n{ctx.memory or '(none)'}",
        f"Oldest part of the conversation:\n{format_transcript(evicted)}",
    ]
    out = []
    if ctx.system_prompt:
        out.append({"role": "system", "content": ctx.system_prompt})
    out.append({"role": "user", "content": "\n\n".join(body)})
    return out


def maybe_compact(ctx: AgentContext, model, cfg: Config, turn: int, seed: int) -> dict | None:
    """Compact `ctx` in place if it is over the trigger. Returns a log record, or None."""
    c = cfg.context
    if c.mode == "none":
        return None
    tokens_before = model.count_tokens(ctx.render())
    if tokens_before <= c.trigger_fraction * c.budget_tokens:
        return None

    limit = c.target_fraction * c.budget_tokens
    if c.mode == "summarize":
        limit -= c.summary_max_tokens  # leave room for the memory block
    evicted = _evict(ctx, model, limit)
    if not evicted:
        return None

    record = {
        "turn": turn,
        "agent": ctx.name,
        "mode": c.mode,
        "evicted_turns": [m["turn"] for m in evicted],
        "tokens_before": tokens_before,
        "memory_before": ctx.memory,
    }
    if c.mode == "summarize":
        result = model.generate(
            build_summary_messages(ctx, evicted, cfg),
            seed=seed + SUMMARY_SEED_OFFSET,
            max_new_tokens=c.summary_max_tokens,
            thinking=False,
        )
        ctx.memory = result.text.strip()
        record.update(
            memory_after=ctx.memory,
            summary_prompt_tokens=result.prompt_tokens,
            summary_tokens=result.new_tokens,
            summary_finish_reason=result.finish_reason,
            summary_seconds=result.seconds,
        )
    else:
        ctx.memory = ""
        record["memory_after"] = ""
    record["tokens_after"] = model.count_tokens(ctx.render())
    return record
