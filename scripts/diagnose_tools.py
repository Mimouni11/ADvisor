#!/usr/bin/env python3
"""Can this model call a tool at all, and if not, where does it break?

Gate 1 recorded no tool call on seven questions, with and without an explicit
instruction to search first. That is consistent with three different faults and
the eval cannot tell them apart:

  1. the tools never reach the model  — binding or template
  2. they reach it and four schemas are too much — capacity
  3. they reach it and it declines                — the model

This asks three questions of increasing difficulty and prints exactly what came
back, so the answer is read rather than inferred.

Usage:
    python scripts/diagnose_tools.py
    python scripts/diagnose_tools.py --model mistral:latest
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.tools import tool                     # noqa: E402

from advisor.config.models import build_chat_model        # noqa: E402
from advisor.config.settings import load_settings         # noqa: E402


@tool
def add(a: int, b: int) -> int:
    """Add two whole numbers together."""
    return a + b


def show(label: str, reply) -> bool:
    """Print what came back, and say whether a tool call was in it."""
    calls = getattr(reply, "tool_calls", None) or []
    content = getattr(reply, "content", reply)
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content)

    print(f"\n--- {label}")
    print(f"    tool_calls : {len(calls)}")
    for call in calls:
        print(f"      -> {call.get('name')}({json.dumps(call.get('args'), default=str)[:120]})")
    text = " ".join(str(content or "").split())
    print(f"    content    : {text[:260] or '(empty)'}")
    if not calls and text:
        # A model that writes a tool call as prose has understood the task and
        # failed at the protocol, which is a different fault from declining.
        for marker in ('"name"', "function", "tool_call", "{\"a\":", "[TOOL"):
            if marker in text:
                print(f"    !! the reply looks like a tool call written as "
                      f"text (found {marker!r}): the model tried and the "
                      f"protocol did not carry it")
                break
    return bool(calls)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    settings = load_settings()
    if args.model:
        settings = dataclasses.replace(settings, model=args.model,
                                       fallback_model="")
    print(f"provider={settings.provider} model={settings.model}")

    model = build_chat_model(dataclasses.replace(settings, fallback_model=""))

    from advisor.agent.bindings import build_tools
    real = build_tools()
    print(f"tools available: {[t.name for t in real]}")

    results = {}

    # 1. One trivial tool. If this fails, nothing about this corpus is the
    #    cause and the model cannot call a tool at all here.
    results["one trivial tool"] = show(
        "one trivial tool: add(2, 3)",
        model.bind_tools([add]).invoke(
            "What is 2 + 3? Use the add tool."))

    # 2. One real tool, which carries a real schema. If the trivial tool worked
    #    and this does not, the schema is the problem, not tool calling.
    directives = [t for t in real if t.name == "search_directives"]
    if directives:
        results["one real tool"] = show(
            "one real tool: search_directives",
            model.bind_tools(directives).invoke(
                "Look up AD 2014-0144R1 using search_directives."))

    # 3. Ramp the count. One real tool works and four do not, so the number is
    #    the limit; where it breaks decides whether binding fewer per step is a
    #    fix or whether nothing short of one tool at a time would do.
    question = ("Which directive references ATR Service Bulletin "
                "ATR72-26-1027? Search the directives before answering.")
    for count in (2, 3, 4):
        subset = real[:count]
        results[f"{count} tools"] = show(
            f"{count} tools: {', '.join(t.name for t in subset)}",
            model.bind_tools(subset).invoke(question))

    print("\n" + "=" * 64)
    for label, called in results.items():
        print(f"  {'called a tool' if called else 'called nothing':15} {label}")

    if not any(results.values()):
        print("\nIt calls nothing even for 2 + 3, so the fault is not this "
              "corpus, these\nschemas or the prompt. Either the tools are not "
              "reaching the model or this\nbuild cannot emit a tool call.")
    elif not results.get("4 tools"):
        worked = [k for k, v in results.items() if v and "tool" in k]
        print(f"\nIt calls a tool with {worked[-1] if worked else 'one'} and "
              f"not with four. The number of\nschemas is the limit, not the "
              f"protocol and not the context: four schemas are\n~1,495 tokens "
              f"against a num_ctx of 8,192, so nothing was truncated.")
        if results.get("2 tools") or results.get("3 tools"):
            print("Binding fewer tools per step would be a real fix. It would "
                  "also be a second\nagent, which the Gemini path does not "
                  "need.")
        else:
            print("It breaks at two, so no routing short of one tool at a "
                  "time would help.")
    else:
        print("\nIt calls tools here. Gate 1's failure is then about this task "
              "rather than\nthe binding, and the prompt is worth another look.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
