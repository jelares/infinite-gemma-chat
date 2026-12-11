"""Gemma wrapper: one set of weights, per-agent KV caches, optional activation capture."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .config import Sampling

THINK_RE = re.compile(r"<\|channel>thought\n?(.*?)(?:<channel\|>|$)", re.DOTALL)
SPECIAL_RE = re.compile(r"<turn\|>|<eos>|<\|turn>|<bos>")


@dataclass
class GenResult:
    text: str
    thinking: str
    prompt_tokens: int
    new_tokens: int
    finish_reason: str  # "stop" | "length"
    seconds: float
    cache_hit: bool = False
    # layer -> float16 array, [hidden] (mean) or [new_tokens, hidden] (per_token)
    activations: dict[int, np.ndarray] = field(default_factory=dict)


def split_thinking(raw: str) -> tuple[str, str]:
    """Split raw decoded output (special tokens kept) into (answer, thinking)."""
    thinking = "\n".join(m.strip() for m in THINK_RE.findall(raw))
    answer = SPECIAL_RE.sub("", THINK_RE.sub("", raw))
    return answer.strip(), thinking


class GemmaModel:
    def __init__(
        self,
        model_id: str,
        sampling: Sampling,
        activation_layers: list[int] | None = None,
        per_token: bool = False,
        reuse_kv_cache: bool = True,
        device: str | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.sampling = sampling
        self.per_token = per_token
        self.reuse_kv_cache = reuse_kv_cache
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id, local_files_only=True, dtype=torch.bfloat16
            )
            .to(self.device)
            .eval()
        )
        self.eos_ids = set(np.atleast_1d(self.model.generation_config.eos_token_id).tolist())
        # cache_key -> (token ids held in the cache, cache object)
        self._caches: dict[str, tuple[list[int], object]] = {}
        self._captured: dict[int, list] = {}
        self._hooks = []
        layers = self.model.model.language_model.layers
        for idx in activation_layers or []:
            if not 0 <= idx < len(layers):
                raise ValueError(f"activation layer {idx} out of range (0..{len(layers) - 1})")
            self._captured[idx] = []
            self._hooks.append(layers[idx].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Last position of each forward call = the state that predicts the next token.
            self._captured[idx].append(hidden[0, -1].detach().float().cpu())

        return hook

    def _ids(self, messages: list[dict], thinking: bool) -> list[int]:
        enc = self.tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=thinking,
            tokenize=True,
            return_dict=True,
        )
        ids = enc["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):  # batched form
            ids = ids[0]
        return list(ids)

    def count_tokens(self, messages: list[dict], thinking: bool = False) -> int:
        return len(self._ids(messages, thinking))

    def drop_cache(self, cache_key: str) -> None:
        self._caches.pop(cache_key, None)

    def generate(
        self,
        messages: list[dict],
        seed: int,
        max_new_tokens: int,
        thinking: bool = False,
        cache_key: str | None = None,
    ) -> GenResult:
        """Generate one reply.

        With `cache_key`, the KV cache from this key's previous call is reused when
        the new prompt extends the cached tokens exactly; otherwise it is rebuilt.
        Gemma's sliding-window layers cannot be cropped, so reuse is extend-only.
        """
        torch = self.torch
        ids = self._ids(messages, thinking)
        cache = None
        if cache_key and self.reuse_kv_cache and cache_key in self._caches:
            cached_ids, cached = self._caches.pop(cache_key)
            if len(cached_ids) < len(ids) and ids[: len(cached_ids)] == cached_ids:
                cache = cached
            del cached_ids, cached

        input_ids = torch.tensor([ids], device=self.device)
        for buf in self._captured.values():
            buf.clear()
        s = self.sampling
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            do_sample=s.temperature > 0,
        )
        if s.temperature > 0:
            kwargs.update(temperature=s.temperature, top_k=s.top_k, top_p=s.top_p)
        if cache is not None:
            kwargs["cache"] = cache
        torch.manual_seed(seed)
        start = time.time()
        with torch.inference_mode():
            out = self.model.generate(**kwargs)
        seconds = time.time() - start

        new_ids = out.sequences[0, len(ids) :].tolist()
        finish = "stop" if new_ids and new_ids[-1] in self.eos_ids else "length"
        if cache_key and self.reuse_kv_cache and out.cache is not None:
            self._caches[cache_key] = (ids + new_ids, out.cache)

        raw = self.tok.decode(new_ids, skip_special_tokens=False)
        text, thought = split_thinking(raw)
        return GenResult(
            text=text,
            thinking=thought,
            prompt_tokens=len(ids),
            new_tokens=len(new_ids),
            finish_reason=finish,
            seconds=seconds,
            cache_hit=cache is not None,
            activations=self._collect_activations(len(new_ids)),
        )

    def _collect_activations(self, n_new: int) -> dict[int, np.ndarray]:
        out = {}
        for idx, buf in self._captured.items():
            if not buf:
                continue
            states = self.torch.stack(buf[:n_new]).numpy()  # one state per generated token
            out[idx] = (states if self.per_token else states.mean(axis=0)).astype(np.float16)
        return out
