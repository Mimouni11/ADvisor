#!/usr/bin/env python3
"""Ask the agent a question and show what it did to answer.

The trace matters as much as the answer: an answer with no tool calls behind it
is the model talking, not the corpus.

Usage:
    python scripts/ask.py "does AD 2011-0229 apply to TS-IMH?"
    python scripts/ask.py "what buffer applies to an emergency AD?" --quiet
    python scripts/ask.py --chat
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warnings  # noqa: E402

from advisor.agent import build_agent, prompt_for  # noqa: E402
from advisor.agent.trace import from_answer, write_trace  # noqa: E402

# The provider warns once per call that this model ignores temperature. True,
# harmless, and it buries the output.
warnings.filterwarnings("ignore", message=".*sampling defaults.*")
from advisor.config import ConfigError, load_settings  # noqa: E402

def show(answer, quiet: bool = False) -> None:
    if not quiet:
        print(f"\n--- {len(answer.tool_calls)} tool call(s), "
              f"{answer.seconds:.1f}s ---")
        for call in answer.tool_calls:
            flag = "" if call.ok else f"  FAILED: {call.error}"
            # Never truncate an argument here. args[:90] once cut
            # cycles_interval=24000 down to "=24", which read as the model
            # passing a nonsense interval — a trace that silently shortens a
            # value manufactures evidence of a bug that does not exist.
            args = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
            print(f"  {call.step}. {call.name}({args}){flag}")
            # Every citation, never a truncated list. Hiding the fifth
            # source made a correctly grounded answer look invented: the
            # reply quoted a table from MPM-AD §3.2 while the trace showed
            # only four other clauses.
            for citation in call.citations:
                print(f"       -> {citation}")
        for violation in answer.output_violations:
            print(f"  !! output rail: {violation}")
        if answer.refused_by_rail:
            print(f"  !! refused by the input rail ({answer.rail_intent}, "
                  f"{answer.rail_seconds * 1000:.0f}ms) — nothing was run")
        if answer.used_fallback:
            print(f"  !! the configured model was refused; "
                  f"{answer.model_used} answered instead")
        if answer.over_budget:
            print("  !! the request did not fit the context window; "
                  "nothing was sent to the model")
        if answer.stopped_at_cap:
            print("  !! stopped at the step cap")
        if answer.answered_without_evidence:
            print("  !! answered with no tool call — this is the model talking")
        print()

    print(answer.text)


def explain_provider_error(error: Exception, settings) -> str:
    """A provider refusing the request is configuration, not a crash.

    A retired model name is the commonest case and arrives as a 404 buried in
    a sixty-line traceback. The name is a setting; say so.
    """
    text = str(error)
    if "NOT_FOUND" in text or "404" in text:
        hint = ""
        if "use models/" in text:
            hint = text.split("use models/", 1)[1].split()[0].rstrip(".,'\"")
            hint = f"\n  Google suggests: {hint}"
        return (f"The provider does not recognise model "
                f"{settings.model!r}.{hint}\n"
                f"  Model names are retired without warning. Set "
                f"ADVISOR_LLM_MODEL in .env to a current one.")
    if "API_KEY" in text or "PERMISSION_DENIED" in text or "401" in text:
        return ("The provider rejected the API key. Check GOOGLE_API_KEY "
                "in .env.")
    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        return ("The provider is rate limiting. Wait, or switch to a local "
                "model with ADVISOR_LLM_PROVIDER=ollama.")
    if "DEADLINE_EXCEEDED" in text or "504" in text or "Timeout" in text:
        return ("The provider took too long and gave up. This is Google's own "
                "deadline, not the local timeout, and it is usually transient."
                "\n  Try again. If it keeps happening the conversation may be "
                "too large: lower ADVISOR_RESULTS so each search returns fewer "
                "passages.")
    if "503" in text or "UNAVAILABLE" in text or "500" in text:
        return ("The provider is unavailable. Transient — try again, or "
                "switch to ADVISOR_LLM_PROVIDER=ollama.")
    return f"{type(error).__name__}: {error}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*", help="what to ask")
    ap.add_argument("--quiet", action="store_true", help="answer only, no trace")
    ap.add_argument("--chat", action="store_true",
                    help="keep a conversation; blank line or 'exit' to stop")
    ap.add_argument("--gemini", action="store_true",
                    help="ask Gemini instead, whatever the environment says; "
                         "model from ADVISOR_GEMINI_MODEL")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-rail", action="store_true",
                    help="skip both rails, to see what they cost")
    ap.add_argument("--trace", action="store_true",
                    help="write a JSON trace of the run; off by default so an "
                         "ordinary question leaves nothing behind")
    args = ap.parse_args()

    try:
        overrides = {}
        if args.gemini:
            # Switching provider by hand means three variables and one of them
            # gets forgotten; this is the whole switch in one place.
            from advisor.config.settings import gemini_overrides  # noqa: PLC0415

            overrides.update(gemini_overrides())
        if args.max_steps:
            overrides["max_steps"] = args.max_steps
        if args.no_rail:
            overrides["input_rail"] = False
            overrides["output_rail"] = False
        settings = load_settings(**overrides)
        print(f"provider={settings.provider} model={settings.model} "
              f"max_steps={settings.max_steps}")

        checkpointer = None
        if args.chat:
            from langgraph.checkpoint.memory import MemorySaver
            checkpointer = MemorySaver()

        def progress(kind: str, detail: str) -> None:
            if args.quiet:
                return
            marker = {"model": "...", "tool": " ->", "tool_done": " <-"}.get(kind, "  ")
            print(f"{marker} {detail}", flush=True)

        agent = build_agent(settings, system_prompt=prompt_for(settings.provider),
                            checkpointer=checkpointer, on_event=progress)
        fallback = (f"  fallback={settings.fallback_model}"
                    if settings.fallback_model else "")
        print(f"rails: input {'on' if settings.input_rail else 'off'}, "
              f"output {'on' if settings.output_rail else 'off'}")
        print(f"timeout={settings.request_timeout:.0f}s{fallback}  "
              f"(first search loads e5 and the reranker, ~10s)")
    except ConfigError as error:
        print(f"configuration problem: {error}")
        return 2

    if args.chat:
        print("conversation started; blank line or 'exit' to stop\n")
        while True:
            try:
                question = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not question or question.lower() in ("exit", "quit"):
                return 0
            try:
                show(agent.ask(question, thread_id="cli"), args.quiet)
            except Exception as error:                  # noqa: BLE001
                print(explain_provider_error(error, settings))
            print()

    question = " ".join(args.question).strip()
    if not question:
        ap.error("ask a question, or use --chat")
    try:
        answer = agent.ask(question)
    except Exception as error:                          # noqa: BLE001
        print(explain_provider_error(error, settings))
        if args.trace:
            # A run that failed is the one worth having evidence about, and
            # the calls made before it died are already recorded.
            path = write_trace(from_answer(
                agent.partial(question, error), question,
                provider=settings.provider, model_configured=settings.model))
            print(f"trace: {path}")
        return 3

    show(answer, args.quiet)
    if args.trace:
        path = write_trace(from_answer(
            answer, question, provider=settings.provider,
            model_configured=settings.model))
        print(f"\ntrace: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
