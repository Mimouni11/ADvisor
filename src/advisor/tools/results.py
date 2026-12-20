"""What a tool returns, including when it fails.

**An agent cannot catch an exception.** It sees whatever the tool returns, so a
tool that raises on an unknown tail number either kills the run or arrives as a
traceback the model has to interpret. "TS-IMZ is not in the fleet" is a fact to
act on, not an error to recover from, so every failure is a value.

**Finding nothing and being asked wrongly are different answers.** A search that
returns no passage has answered the question: there is nothing on that subject.
A search with a misspelt filter has not been asked a valid question at all.
Collapsing them produces the worst failure this system has — an engineer reading
"nothing found" as "no AD applies". They are separate outcomes with separate
fields.

Everything here is JSON-serialisable, because it crosses into the model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date
from typing import Any


@dataclass
class ToolResult:
    """One tool's answer: data, or a reason there is none."""

    tool: str
    ok: bool = True
    data: Any = None
    error: str = ""              # a short code the agent can branch on
    message: str = ""            # what to tell a person
    notes: list[str] = field(default_factory=list)   # warnings that must travel

    @classmethod
    def failed(cls, tool: str, error: str, message: str) -> "ToolResult":
        return cls(tool=tool, ok=False, error=error, message=message)

    @classmethod
    def empty(cls, tool: str, message: str) -> "ToolResult":
        """Nothing found. A valid question with an empty answer.

        ``ok`` stays true: the tool worked, the corpus simply has nothing. The
        agent must be able to tell this from a malformed request, because only
        one of them means "no requirement exists".
        """
        return cls(tool=tool, ok=True, data=[], message=message)

    @property
    def found_nothing(self) -> bool:
        return self.ok and not self.data

    def as_dict(self) -> dict:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "data": jsonable(self.data),
            **({"error": self.error} if self.error else {}),
            **({"message": self.message} if self.message else {}),
            **({"notes": self.notes} if self.notes else {}),
        }


def jsonable(value: Any) -> Any:
    """Convert to something json.dumps accepts, recursively."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, date):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return str(value)
