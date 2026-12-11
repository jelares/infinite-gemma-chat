"""Run directory: append-only logs, atomic checkpoint, resume.

  config.yaml        resolved config
  meta.json          model snapshot, library versions, git commit
  turns.jsonl        one record per turn (ground truth; never compacted)
  compactions.jsonl  one record per compaction event
  state.json         both agent contexts + next turn index, rewritten every turn
  activations/       layer_<L>_mean.f16 (one float16 vector per turn, record i = turn i)
                     per_token/turn_<i>.npz when activations.per_token is on
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import yaml


def new_run_dir(root: str | Path, run_name: str) -> Path:
    path = Path(root) / f"{run_name}-{time.strftime('%Y%m%d-%H%M%S')}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _prune_jsonl(path: Path, next_turn: int) -> None:
    """Drop records at or after `next_turn` (written after the last checkpoint)."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        try:
            if json.loads(line)["turn"] < next_turn:
                keep.append(line)
        except (json.JSONDecodeError, KeyError):
            continue  # a line cut off mid-write
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(line + "\n" for line in keep))
    os.replace(tmp, path)


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.turns_path = self.dir / "turns.jsonl"
        self.compactions_path = self.dir / "compactions.jsonl"
        self.state_path = self.dir / "state.json"
        self.act_dir = self.dir / "activations"

    def write_config(self, config: dict, meta: dict) -> None:
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))

    def read_config(self) -> dict:
        return yaml.safe_load((self.dir / "config.yaml").read_text())

    @staticmethod
    def _append(path: Path, record: dict) -> None:
        with path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def append_turn(self, record: dict) -> None:
        self._append(self.turns_path, record)

    def append_compaction(self, record: dict) -> None:
        self._append(self.compactions_path, record)

    def save_state(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False))
        os.replace(tmp, self.state_path)

    def load_state(self) -> dict:
        """Load the checkpoint and trim the logs back to it."""
        state = json.loads(self.state_path.read_text())
        next_turn = state["next_turn"]
        _prune_jsonl(self.turns_path, next_turn)
        _prune_jsonl(self.compactions_path, next_turn)
        if self.act_dir.exists():
            for path in self.act_dir.glob("layer_*_mean.f16"):
                width = int(path.with_suffix(".width").read_text())
                with path.open("r+b") as f:
                    f.truncate(next_turn * width * 2)
            for path in self.act_dir.glob("per_token/turn_*.npz"):
                if int(path.stem.split("_")[1]) >= next_turn:
                    path.unlink()
        return state

    def save_activations(self, turn: int, activations: dict[int, np.ndarray]) -> None:
        if not activations:
            return
        self.act_dir.mkdir(exist_ok=True)
        if next(iter(activations.values())).ndim == 2:
            (self.act_dir / "per_token").mkdir(exist_ok=True)
            np.savez(
                self.act_dir / "per_token" / f"turn_{turn:07d}.npz",
                **{f"layer_{k}": v for k, v in activations.items()},
            )
            return
        for layer, vec in activations.items():
            path = self.act_dir / f"layer_{layer}_mean.f16"
            path.with_suffix(".width").write_text(str(vec.shape[0]))
            with path.open("ab") as f:
                f.write(vec.astype(np.float16).tobytes())


def load_mean_activations(run_dir: str | Path, layer: int) -> np.ndarray:
    """Return [turns, hidden] float16 for a layer's mean-pooled activations."""
    path = Path(run_dir) / "activations" / f"layer_{layer}_mean.f16"
    width = int(path.with_suffix(".width").read_text())
    return np.fromfile(path, dtype=np.float16).reshape(-1, width)
