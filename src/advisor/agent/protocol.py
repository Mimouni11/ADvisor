"""Telling a broken tool call apart from an answer.

A model asks for a tool by emitting a structured call that the runtime parses
and hands back as ``tool_calls``. When the model gets the shape slightly wrong
the runtime parses nothing, the text arrives as ordinary content, and a loop
that only looks at ``tool_calls`` sees a message with none — an answer.

Two queries in run-20261225T180144 finished with this as their answer::

    <tool_call>
    <function=search_directives>

Nothing was retrieved, nothing was answered, and the eval scored both as the
model answering badly. They are not that. The model asked for a tool and the
call was dropped between it and the runtime, which is a different finding and
belongs in a different column: a wrong answer is the model's fault, a dropped
call is the stack's.

Three shapes turn up, all of them real:

* ``<tool_call><function=name>{...}</function></tool_call>`` — the Hermes/Qwen
  XML form, which nemotron-3-nano emits intermittently
* ``[TOOL_CALLS] [{"name": ..., "arguments": {...}}]`` — the Mistral form,
  which mistral:latest emitted as prose once more than one tool was bound
* bare ``[{"name": ..., "arguments": {...}}]`` — the same without its marker

A complete one can be executed as though the runtime had parsed it. A truncated
one cannot, and must not be guessed at: calling ``search_directives`` with
invented arguments would put a fabricated search behind a real-looking answer,
which is the failure this whole system exists to prevent.
"""

from __future__ import annotations

import json
import re

# The markers, each anchored to how that family writes a call.
_XML_OPEN = re.compile(r"<tool_call\b|<function\s*=", re.I)
_MISTRAL_MARKER = re.compile(r"\[TOOL_CALLS\]", re.I)
_BARE_JSON = re.compile(
    r"\{\s*\"name\"\s*:\s*\"[^\"]+\"\s*,\s*\"arguments\"\s*:", re.I)

# A complete XML call: the name, then a JSON object of arguments.
_XML_CALL = re.compile(
    r"<function\s*=\s*([A-Za-z_][\w]*)\s*>\s*(\{.*?\})\s*</function>",
    re.I | re.S)
# The same without a closing tag, which Ollama's own parsers also accept.
_XML_LOOSE = re.compile(
    r"<function\s*=\s*([A-Za-z_][\w]*)\s*>\s*(\{.*\})", re.I | re.S)

RETRY = (
    "Your last message was a malformed tool call and no tool ran. Call the "
    "tool again in the proper format, or give your final answer from what you "
    "already have. Do not write the call out as text."
)

TRUNCATED = "the call was cut off before its arguments"
UNPARSED = "the call did not parse"
RESCUED = "the call was parsed by hand and run"
GAVE_UP = "the model kept writing calls as text"


def looks_like_a_tool_call(text: str) -> bool:
    """True when this text is a tool call rather than an answer.

    Deliberately narrow. A model may legitimately mention a tool by name — the
    prompt names all four — and an answer that says "search_directives returned
    nothing" is an answer. Only the markup counts.
    """
    if not text:
        return False
    return bool(_XML_OPEN.search(text)
                or _MISTRAL_MARKER.search(text)
                or _BARE_JSON.search(text))


def salvage(text: str, known: set[str] | None = None) -> list[dict]:
    """The calls in this text, in LangChain's shape, or an empty list.

    A call is returned only when both its name and its arguments are there. A
    name on its own is a truncated call: the arguments are what the model chose
    and inventing them would put a search nobody asked for behind an answer.

    ``known`` restricts the names to the tools actually bound, so a model
    inventing ``web_search`` does not produce a call that fails downstream.
    """
    if not text:
        return []

    found: list[dict] = []

    def keep(name: str, raw: str) -> None:
        if known is not None and name not in known:
            return
        try:
            args = json.loads(raw)
        except (ValueError, TypeError):
            return
        if isinstance(args, dict):
            found.append({"name": name, "args": args, "id": f"salvaged-{len(found)}"})

    for match in _XML_CALL.finditer(text):
        keep(match.group(1), match.group(2))
    if not found:
        for match in _XML_LOOSE.finditer(text):
            keep(match.group(1), match.group(2))

    if not found:
        # Mistral's form, with or without its marker: a JSON array or object
        # carrying name and arguments.
        for blob in re.findall(r"(\[.*?\]|\{.*?\})", text, re.S):
            try:
                parsed = json.loads(blob)
            except (ValueError, TypeError):
                continue
            for item in (parsed if isinstance(parsed, list) else [parsed]):
                if isinstance(item, dict) and "name" in item:
                    args = item.get("arguments", item.get("args"))
                    if isinstance(args, dict):
                        keep(item["name"], json.dumps(args))
            if found:
                break

    return found


def why(text: str) -> str:
    """A short reason, for the trace, when a call could not be rescued."""
    if _XML_OPEN.search(text or "") and not re.search(r"\{", text or ""):
        return TRUNCATED
    return UNPARSED
