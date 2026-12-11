"""Harness tests against a stub model (no weights needed)."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from igc.compression import maybe_compact  # noqa: E402
from igc.config import config_from_dict  # noqa: E402
from igc.context import AgentContext  # noqa: E402
from igc.model import GenResult, split_thinking  # noqa: E402
from igc.run import initial_state, run_loop  # noqa: E402
from igc.store import RunStore  # noqa: E402


class StubModel:
    """Counts whitespace words as tokens; replies are a deterministic function of the seed."""

    def __init__(self, words_per_turn=40):
        self.words_per_turn = words_per_turn
        self.calls = []

    def count_tokens(self, messages, thinking=False):
        return sum(len(m["content"].split()) + 4 for m in messages)

    def drop_cache(self, key):
        pass

    def generate(self, messages, seed, max_new_tokens, thinking=False, cache_key=None):
        self.calls.append(messages)
        rng = random.Random(seed)
        n = min(self.words_per_turn, max_new_tokens)
        text = " ".join(f"w{rng.randrange(1000)}" for _ in range(n))
        return GenResult(text, "", self.count_tokens(messages), n, "stop", 0.0)


def make_cfg(mode, **stop):
    return config_from_dict(
        {
            "sampling": {"max_new_tokens": 40},
            "context": {
                "budget_tokens": 1000,
                "mode": mode,
                "trigger_fraction": 0.75,
                "target_fraction": 0.30,
                "summary_max_tokens": 60,
            },
            "stop": stop,
        }
    )


def run(tmp_path, cfg, model=None, state=None):
    store = RunStore(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    state = state or initial_state(cfg)
    reason = run_loop(cfg, model or StubModel(), store, state)
    return reason, state, store


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_alternating(ctx):
    roles = [m["role"] for m in ctx.messages]
    assert roles[0] == "user"
    assert all(a != b for a, b in zip(roles, roles[1:]))


@pytest.mark.parametrize("mode", ["summarize", "sliding_window"])
def test_compaction_keeps_recent_turns_and_alternation(tmp_path, mode):
    cfg = make_cfg(mode, max_turns=120)
    model = StubModel()
    reason, state, store = run(tmp_path, cfg, model)
    assert reason == "max_turns"
    compactions = read_jsonl(store.compactions_path)
    assert len(compactions) >= 4
    for c in compactions:
        assert c["tokens_before"] > 750
        assert c["tokens_after"] <= 300
        assert c["evicted_turns"] == sorted(c["evicted_turns"])
        assert (c["memory_after"] != "") == (mode == "summarize")
    for ctx in state["agents"].values():
        assert_alternating(ctx)
        assert len(ctx.messages) >= 2  # recent turns survive verbatim
        assert model.count_tokens(ctx.render()) <= cfg.context.budget_tokens
    turns = read_jsonl(store.turns_path)
    assert [t["turn"] for t in turns] == list(range(120))
    assert all(t["context_tokens"] + 40 <= 1000 for t in turns)


def test_summary_lineage(tmp_path):
    cfg = make_cfg("summarize", max_turns=120)
    _, _, store = run(tmp_path, cfg)
    by_agent = {}
    for c in read_jsonl(store.compactions_path):
        assert c["memory_before"] == by_agent.get(c["agent"], "")
        by_agent[c["agent"]] = c["memory_after"]


def test_summary_call_sees_previous_memory_and_evicted_turns():
    cfg = make_cfg("summarize")
    model = StubModel()
    ctx = AgentContext("A", "sys", cfg.context.memory_header, memory="OLDNOTES")
    for i in range(20):
        ctx.add("user", f"other{i} " * 30, 2 * i)
        ctx.add("assistant", f"mine{i} " * 30, 2 * i + 1)
    ctx.add("user", "latest", 40)
    record = maybe_compact(ctx, model, cfg, turn=41, seed=1)
    prompt = model.calls[0][-1]["content"]
    assert "OLDNOTES" in prompt and "Other: other0" in prompt and "You: mine0" in prompt
    assert "latest" not in prompt
    assert ctx.messages[-1]["content"] == "latest"
    assert record["evicted_turns"][0] == 0
    assert_alternating(ctx)


def test_mode_none_stops_when_full(tmp_path):
    cfg = make_cfg("none")
    reason, state, store = run(tmp_path, cfg)
    assert reason == "context_full"
    assert not store.compactions_path.exists()
    assert len(read_jsonl(store.turns_path)) == state["next_turn"] > 5


def test_resume_matches_uninterrupted_run(tmp_path):
    full_cfg = make_cfg("summarize", max_turns=80)
    _, _, full = run(tmp_path / "full", full_cfg)

    part_cfg = make_cfg("summarize", max_turns=37)
    _, _, part = run(tmp_path / "part", part_cfg)
    # Simulate a crash after a turn was logged but before its checkpoint.
    part.append_turn({"turn": 37, "agent": "B", "text": "orphan"})
    saved = part.load_state()
    state = {
        "next_turn": saved["next_turn"],
        "speaker": saved["speaker"],
        "agents": {k: AgentContext.from_dict(v) for k, v in saved["agents"].items()},
    }
    run(tmp_path / "part", full_cfg, state=state)

    texts = lambda s: [(t["turn"], t["agent"], t["text"]) for t in read_jsonl(s.turns_path)]
    assert texts(part) == texts(full)
    assert read_jsonl(part.compactions_path) == read_jsonl(full.compactions_path)


def test_empty_generation_uses_placeholder(tmp_path):
    cfg = make_cfg("none", max_turns=4)
    reason, state, store = run(tmp_path, cfg, StubModel(words_per_turn=0))
    turns = read_jsonl(store.turns_path)
    assert all(t["empty"] and t["text"] == "" for t in turns)
    assert state["agents"]["A"].messages[-1]["content"] == cfg.empty_placeholder


def test_split_thinking():
    raw = "<|channel>thought\nplan it<channel|>The answer.<turn|>"
    assert split_thinking(raw) == ("The answer.", "plan it")
    assert split_thinking("Just text.<turn|>") == ("Just text.", "")
    assert split_thinking("<|channel>thought\ncut off mid") == ("", "cut off mid")


def test_config_rejects_unknown_keys_and_tiny_budgets():
    with pytest.raises(ValueError):
        config_from_dict({"context": {"bugdet_tokens": 5}})
    with pytest.raises(ValueError):
        config_from_dict({"context": {"budget_tokens": 1024}})
