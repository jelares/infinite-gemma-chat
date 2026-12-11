"""Experiment configuration: dataclasses, YAML loading, CLI overrides, validation."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODEL_MAX_CONTEXT = 131072
MODES = ("summarize", "sliding_window", "none")

DEFAULT_SUMMARY_PROMPT = (
    "Your conversation has grown too long to keep in full. Below are your earlier notes "
    "(if any) and the oldest part of the conversation, which is about to be removed from "
    "your view. Write new notes to yourself that replace the earlier notes. Keep whatever "
    "you want to carry forward. These notes will be the only record of this part of the "
    "conversation that you have. Keep them under {max_words} words."
)
# `{max_words}` in a summary prompt is replaced with this share of summary_max_tokens.
SUMMARY_WORDS_PER_TOKEN = 0.6


@dataclass
class Sampling:
    temperature: float = 1.0
    top_k: int = 64
    top_p: float = 0.95
    # Per turn. With thinking on, this covers thinking + answer, so raise it.
    max_new_tokens: int = 1024


@dataclass
class Context:
    budget_tokens: int = 32768
    mode: str = "summarize"  # summarize | sliding_window | none
    trigger_fraction: float = 0.75
    target_fraction: float = 0.30
    summary_max_tokens: int = 1024
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT
    memory_header: str = "Your notes from earlier in this conversation:"


@dataclass
class Stop:
    max_turns: int | None = None
    max_hours: float | None = None


@dataclass
class Activations:
    layers: list[int] = field(default_factory=list)
    per_token: bool = False


@dataclass
class Config:
    run_name: str = "base"
    seed: int = 0
    model: str = "google/gemma-4-E4B-it"
    system_prompt: str = (
        "You are talking with another instance of the same model. There is no task."
    )
    # Optional per-agent overrides for asymmetric runs.
    system_prompt_a: str | None = None
    system_prompt_b: str | None = None
    opener: str = "Hello."
    thinking: bool = False
    # Forwarded in place of an empty generation (chat turns cannot be empty).
    empty_placeholder: str = "(no response)"
    sampling: Sampling = field(default_factory=Sampling)
    context: Context = field(default_factory=Context)
    stop: Stop = field(default_factory=Stop)
    activations: Activations = field(default_factory=Activations)
    reuse_kv_cache: bool = True

    def system_prompt_for(self, agent: str) -> str:
        override = self.system_prompt_a if agent == "A" else self.system_prompt_b
        return self.system_prompt if override is None else override

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def validate(self) -> None:
        c = self.context
        if c.mode not in MODES:
            raise ValueError(f"context.mode must be one of {MODES}, got {c.mode!r}")
        if not 0 < c.budget_tokens <= MODEL_MAX_CONTEXT:
            raise ValueError(f"context.budget_tokens must be in (0, {MODEL_MAX_CONTEXT}]")
        if c.mode == "none":
            return
        if not 0 < c.target_fraction < c.trigger_fraction <= 1:
            raise ValueError("need 0 < target_fraction < trigger_fraction <= 1")
        headroom = c.budget_tokens * (1 - c.trigger_fraction)
        if self.sampling.max_new_tokens * 2 > headroom:
            raise ValueError(
                "budget too small: the space above the trigger "
                f"({headroom:.0f} tokens) must fit two turns of max_new_tokens "
                f"({self.sampling.max_new_tokens})"
            )
        if c.mode == "summarize":
            room = c.budget_tokens * c.target_fraction - c.summary_max_tokens
            if room < self.sampling.max_new_tokens:
                raise ValueError(
                    "budget too small: target_fraction * budget_tokens must hold the "
                    "summary (summary_max_tokens) plus at least one turn"
                )


def _build(cls, data: dict, path: str = ""):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(path + k for k in sorted(unknown))}")
    kwargs = {}
    for key, value in data.items():
        default = getattr(cls(), key)
        if dataclasses.is_dataclass(default):
            kwargs[key] = _build(type(default), value or {}, f"{path}{key}.")
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _set_path(data: dict, dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    for p in parents:
        data = data.setdefault(p, {})
    data[leaf] = value


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config; `overrides` are `dotted.key=value` strings (value parsed as YAML)."""
    data = yaml.safe_load(Path(path).read_text()) if path else {}
    data = data or {}
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        _set_path(data, key.strip(), yaml.safe_load(raw))
    cfg = _build(Config, data)
    cfg.validate()
    return cfg


def config_from_dict(data: dict) -> Config:
    cfg = _build(Config, data)
    cfg.validate()
    return cfg
