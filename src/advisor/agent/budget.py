"""How much of the context window a request is about to use.

**The failure this prevents is invisible.** A prompt over the model's window is
not rejected by most runtimes — it is truncated, and usually from the front,
which is exactly where the system prompt and the tool schemas live. The model
then stops following instructions it can no longer see, calls tools it no
longer knows about, and nothing anywhere reports a problem. The answer simply
gets worse.

It cannot happen on Gemini's million-token window. It happens readily on a
local model: Ollama's default is 2048 tokens, and four tool schemas, a system
prompt and five retrieved chunks do not fit in that. The check lives here so
that switching provider does not quietly change what the agent is capable of.

**The estimate is deliberately rough.** Counting exactly needs the provider's
own tokeniser, which differs per model and costs a call to obtain. Four
characters per token is close enough for a guard whose job is to notice
"this is about to be half-eaten", and the margin below absorbs the error.
"""

from __future__ import annotations

from dataclasses import dataclass

CHARS_PER_TOKEN = 4

# How much of the window to leave for the reply. A request that exactly fills
# the window leaves no room to answer, which fails as surely as overflowing.
RESERVED_FOR_REPLY = 0.2

# The estimate is approximate, so act before the true limit rather than at it.
SAFETY_MARGIN = 0.9


class ContextBudgetError(RuntimeError):
    """The request will not fit, with what to do about it."""


@dataclass(frozen=True)
class Budget:
    """What a request is about to cost against the window."""

    window: int
    estimated: int
    messages: int = 0
    tools: int = 0
    system: int = 0

    @property
    def usable(self) -> int:
        """Tokens available to the request, after reserving room to answer."""
        return int(self.window * (1 - RESERVED_FOR_REPLY) * SAFETY_MARGIN)

    @property
    def fits(self) -> bool:
        return self.estimated <= self.usable

    @property
    def fraction(self) -> float:
        return self.estimated / self.usable if self.usable else 0.0

    def explain(self) -> str:
        return (f"about {self.estimated} tokens "
                f"({self.messages} conversation, {self.tools} tool schemas, "
                f"{self.system} system prompt) against a usable "
                f"{self.usable} of a {self.window}-token window")


def estimate_tokens(text) -> int:
    """Roughly how many tokens a piece of text is worth."""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def _message_text(message) -> str:
    content = getattr(message, "content", message)
    parts = [str(content)]
    # A tool call is text the model is about to be charged for, even though it
    # is not in the content.
    for call in (getattr(message, "tool_calls", None) or []):
        parts.append(str(call))
    return " ".join(parts)


def measure(messages, tools=(), system_prompt: str = "",
            window: int = 0) -> Budget:
    """Estimate what this request costs against ``window``."""
    message_tokens = sum(estimate_tokens(_message_text(m)) for m in messages)
    tool_tokens = sum(
        estimate_tokens(getattr(t, "description", "")) +
        estimate_tokens(getattr(t, "args_schema", ""))
        for t in tools)
    system_tokens = estimate_tokens(system_prompt)

    return Budget(window=window,
                  estimated=message_tokens + tool_tokens + system_tokens,
                  messages=message_tokens, tools=tool_tokens,
                  system=system_tokens)


def advice(budget: Budget, provider: str = "") -> str:
    """What the person running this can actually do about it."""
    lines = [f"The request will not fit: {budget.explain()}."]
    if provider == "ollama":
        lines.append("Raise OLLAMA_NUM_CTX — Ollama's own default of 2048 "
                     "cannot hold four tool schemas and five retrieved "
                     "passages.")
    lines.append("Lower ADVISOR_RESULTS so each search returns fewer "
                 "passages, or ADVISOR_MAX_STEPS so fewer accumulate.")
    lines.append("Nothing was sent: an over-long prompt is truncated from the "
                 "front by most runtimes, which silently removes the system "
                 "prompt and the tool schemas.")
    return " ".join(lines)
