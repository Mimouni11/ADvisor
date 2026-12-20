#!/usr/bin/env python3
"""Time the provider directly, with and without tool schemas.

The agent makes several calls and loads local models, so a slow run says
nothing about which part is slow. This calls the provider alone.

Usage:
    python scripts/check_model.py
    python scripts/check_model.py --model gemini-3.8-flash-lite
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message=".*sampling defaults.*")

from advisor.config import build_chat_model, load_settings  # noqa: E402


def timed(label: str, call) -> bool:
    print(f"{label:38}", end="", flush=True)
    started = time.time()
    try:
        reply = call()
    except Exception as error:                          # noqa: BLE001
        print(f"FAILED after {time.time() - started:5.1f}s  "
              f"{type(error).__name__}: {str(error)[:90]}")
        return False
    elapsed = time.time() - started
    calls = getattr(reply, "tool_calls", None)
    summary = f"tool_calls={[c['name'] for c in calls]}" if calls else \
        f"{str(getattr(reply, 'content', ''))[:50]!r}"
    print(f"{elapsed:5.1f}s  {summary}")
    return True


def list_models() -> int:
    """What this API key can reach, asked of the API rather than guessed.

    Model names are retired and replaced without notice — gemini-2.0-flash was
    gone, and its suggested replacement is overloaded. Guessing a third time is
    not a plan.
    """
    from advisor.config.settings import load_settings as _load  # noqa: PLC0415

    settings = _load()
    try:
        from google import genai  # noqa: PLC0415

        from advisor.config.settings import require_api_key  # noqa: PLC0415

        client = genai.Client(api_key=require_api_key(settings))
        rows = []
        for model in client.models.list():
            actions = set(getattr(model, "supported_actions", None) or [])
            if actions and "generateContent" not in actions:
                continue
            rows.append(model.name.replace("models/", ""))
    except Exception as error:                          # noqa: BLE001
        print(f"could not list models: {type(error).__name__}: {error}")
        return 1

    print(f"{len(rows)} models this key can call:\n")
    for name in sorted(rows):
        print(f"  {name}")
    print("\nPut one in .env as ADVISOR_LLM_MODEL, then:")
    print("  python scripts/check_model.py --model <name>")
    return 0


# Text models that plausibly do tool calling. Image, music, deep-research and
# the unlabelled code-named models are left out: this agent needs one thing,
# which is a model that reliably emits a tool call.
CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def sweep(timeout: float) -> int:
    """Time each candidate on a call that must produce a tool call.

    A model that answers quickly but will not call a tool is useless here, so
    the test is the thing the agent actually needs, not a plain completion.
    """
    from advisor.agent.bindings import build_tools  # noqa: PLC0415

    tools = build_tools()
    question = "What planning buffer applies to an Emergency AD?"
    results = []

    print(f"{len(CANDIDATES)} candidates, {timeout:.0f}s timeout, "
          f"asking for a tool call\n")
    for name in CANDIDATES:
        print(f"  {name:26}", end="", flush=True)
        try:
            settings = load_settings(model=name, request_timeout=timeout)
            model = build_chat_model(settings).bind_tools(tools)
            started = time.time()
            reply = model.invoke(question)
            elapsed = time.time() - started
        except Exception as error:                      # noqa: BLE001
            code = next((c for c in ("503", "504", "429", "404", "400")
                         if c in str(error)), "")
            print(f"  failed {code} {type(error).__name__}")
            continue

        called = [c["name"] for c in (getattr(reply, "tool_calls", None) or [])]
        verdict = f"called {called[0]}" if called else "NO TOOL CALL"
        print(f"  {elapsed:5.1f}s  {verdict}")
        if called:
            results.append((elapsed, name, called[0]))

    if not results:
        print("\nNothing worked. Google may be broadly overloaded — try again "
              "later, or switch to ADVISOR_LLM_PROVIDER=ollama.")
        return 1

    results.sort()
    print(f"\nFastest that called a tool: {results[0][1]} "
          f"({results[0][0]:.1f}s)")
    print(f"Put it in .env:  ADVISOR_LLM_MODEL={results[0][1]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--list", action="store_true",
                    help="which models this key can actually use")
    ap.add_argument("--sweep", action="store_true",
                    help="time the flash-class candidates and rank them")
    args = ap.parse_args()

    if args.list:
        return list_models()
    if args.sweep:
        return sweep(args.timeout)

    overrides = {"request_timeout": args.timeout}
    if args.model:
        overrides["model"] = args.model
    settings = load_settings(**overrides)
    print(f"provider={settings.provider} model={settings.model} "
          f"timeout={settings.request_timeout:.0f}s\n")

    model = build_chat_model(settings)

    # 1. The smallest possible call. If this is slow, nothing else matters.
    timed("plain call, no tools", lambda: model.invoke("Reply with the word OK."))

    # 2. The same call with four tool schemas attached. If only this is slow,
    #    the schemas are the cost, not the model.
    from advisor.agent.bindings import build_tools  # noqa: PLC0415

    tools = build_tools()
    schema_chars = sum(len(t.description) for t in tools)
    with_tools = model.bind_tools(tools)
    timed(f"with {len(tools)} tools ({schema_chars} desc chars)",
          lambda: with_tools.invoke("Reply with the word OK."))

    # 3. A call that should make it choose a tool.
    timed("a question needing a tool",
          lambda: with_tools.invoke(
              "What planning buffer applies to an Emergency AD?"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
