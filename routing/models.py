"""Trusted configuration and local messages."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    role: str
    text: str
    private: bool = False


@dataclass(frozen=True)
class History:
    prior: tuple[Message, ...] = ()
    intermediate: tuple[Message, ...] = ()
    current: tuple[Message, ...] = ()

    def all_items(self):
        return self.prior + self.intermediate + self.current

    def recipient_view(self):
        return tuple(m for m in self.all_items()
                     if m.role in ("user", "assistant") and not m.private)


@dataclass(frozen=True)
class Transfer:
    destination: str
    reason: str
    enabled: bool = True


@dataclass(frozen=True)
class Metadata:
    reason: str
    priority: str

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or set(data) != {"reason", "priority"}:
            raise ValueError("expected reason and priority only")
        if data["reason"] not in ("order_status", "return_policy", "general"):
            raise ValueError("invalid reason")
        if data["priority"] not in ("normal", "urgent"):
            raise ValueError("invalid priority")
        return cls(**data)


@dataclass(frozen=True)
class Result:
    specialist: str
    response: str
    metadata: Metadata
    visible: tuple[Message, ...]
