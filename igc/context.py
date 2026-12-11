"""One agent's view of the conversation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentContext:
    """What a single agent sees: system prompt, compacted memory, recent messages.

    `messages` always starts with a `user` turn and alternates strictly. Each
    entry is {"role", "content", "turn"}, where `turn` is the global turn index
    that produced it (-1 for the seeded opener).
    """

    name: str
    system_prompt: str
    memory_header: str
    memory: str = ""
    messages: list[dict] = field(default_factory=list)

    def system_text(self) -> str:
        parts = [self.system_prompt] if self.system_prompt else []
        if self.memory:
            parts.append(f"{self.memory_header}\n{self.memory}")
        return "\n\n".join(parts)

    def render(self) -> list[dict]:
        """Chat messages in the form the tokenizer's chat template expects."""
        out = []
        system = self.system_text()
        if system:
            out.append({"role": "system", "content": system})
        out.extend({"role": m["role"], "content": m["content"]} for m in self.messages)
        return out

    def add(self, role: str, content: str, turn: int) -> None:
        if self.messages and self.messages[-1]["role"] == role:
            raise ValueError(f"agent {self.name}: two consecutive {role!r} turns")
        self.messages.append({"role": role, "content": content, "turn": turn})

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "system_prompt": self.system_prompt,
            "memory_header": self.memory_header,
            "memory": self.memory,
            "messages": self.messages,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgentContext":
        return cls(**data)
