"""The browser interface: a conversation with the agent (T-90).

Three things make this more than a text box around ``agent.ask``.

**The thinking is the real thing.** The agent announces each tool call and each
model call through ``on_event`` as it happens. ``ask`` is blocking, so it runs
on a thread and its events arrive through a queue, which the generator feeding
the page drains. What the opened thinking shows is therefore what ran, in the
order it ran, with its own timings, not a story composed afterwards.

**The answer does not stream.** The agent returns it whole. Pretending
otherwise would mean faking a typing effect over text that already exists, and
a demo that fakes its own latency is worse than one that shows it honestly.

**Warnings go above the answer, in red, and cannot be collapsed.** The output
rail exists to say an answer may be wrong. The one thing that must not happen
is a reader taking a deadline from a flagged answer because the flag was
somewhere else on the page.

One agent is shared by every session, because loading e5 and the reranker costs
about ten seconds and holding two copies on a 4 GiB card is not possible.
Sessions are kept apart by thread id, and a lock serialises turns: the loop
records its calls on the instance, so two tabs asking at once would interleave
into one trace.
"""

from __future__ import annotations

import os
import queue
import threading
import uuid
from collections.abc import Iterator

from advisor.agent import build_agent, prompt_for
from advisor.config.settings import ConfigError, load_settings
from advisor.ui.presenter import Turn, present

#: Styling. Gradio renders markdown, so the warning is a block with its own
#: colour rather than a class the theme might restyle.
CSS = """
.advisor-warning {
  border-left: 4px solid #b91c1c;
  background: #fef2f2;
  color: #7f1d1d;
  padding: 0.7em 0.9em;
  margin: 0 0 0.9em 0;
  border-radius: 4px;
  font-weight: 600;
  line-height: 1.45;
}
.advisor-evidence {
  border-left: 3px solid #cbd5e1;
  padding: 0.4em 0.9em;
  margin: 0.9em 0 0 0;
  font-size: 0.88em;
  color: #475569;
}
.advisor-evidence code { font-size: 0.95em; }
"""

INTRO = """
### ADvisor

Ask whether an EASA Airworthiness Directive applies to an aircraft in the
fleet, what it requires, and by when. ATR 72 and A320 families.

Answers are built from the directives themselves and from this organisation's
AD maintenance policy. Anything the system cannot support from a document it
either declines to say, or says with a warning above it.
"""

EXAMPLES = [
    "Does AD 2020-0227R1 apply to TS-IMC?",
    "Which group is TS-IMC in for AD 2025-0173?",
    "What buffer does our manual add to a compliance deadline?",
    "Has AD 2010-0063-E been superseded?",
]

#: Events worth showing. Anything else the loop announces is noise on a page.
SHOWN = ("tool", "model", "rail", "output_rail", "protocol", "rejected",
         "budget")

#: One agent per model, built on first use. Importing this module stays cheap,
#: and a configuration problem is reported on the page rather than at the
#: terminal. Switching model is cheap too: the retriever is cached in
#: advisor.tools.search, so e5 and the reranker are loaded once however many
#: agents are built.
_agents: dict[str, tuple] = {}
_memory = None
_lock = threading.Lock()

#: provider and model in one dropdown value. Model names contain colons
#: (``nemotron-3-nano:4b``), so the separator cannot be one.
SEPARATOR = "|"


def model_key(provider: str, model: str) -> str:
    return f"{provider}{SEPARATOR}{model}"


def split_key(key: str) -> tuple[str, str]:
    provider, _, model = (key or "").partition(SEPARATOR)
    return provider, model


def pulled_models() -> list[str]:
    """What Ollama has pulled, or nothing if it is not running."""
    try:
        import ollama  # noqa: PLC0415

        found = [m.get("model") or m.get("name")
                 for m in ollama.list().get("models", [])]
        return sorted(n for n in found if n)
    except Exception:                                   # noqa: BLE001
        return []


def local_models() -> list[str]:
    """The local models to offer, whether or not Ollama is up right now.

    Asking Ollama is the better list: it names what is actually pulled, so no
    choice fails at the first question. But it is only available while the
    server is, and a picker that silently loses half its options when the
    server is asleep is worse than one that offers them and reports plainly
    that Ollama is not running. The configured model is therefore always
    offered, and anything else Ollama reports is added to it.
    """
    configured = _env_model()
    pulled = pulled_models()
    return [*([configured] if configured and configured not in pulled else []),
            *pulled]


def _env_model() -> str:
    """The local model this machine is configured for, from ``.env``.

    Read through load_settings rather than os.environ, because .env is only in
    the environment once something has loaded it — the mistake that made
    --gemini ignore both of its own variables.
    """
    try:
        settings = load_settings()
    except ConfigError:
        return ""
    return settings.model if settings.provider == "ollama" else ""


def available_models() -> list[tuple[str, str]]:
    """The choices, as (label, value), cloud first.

    Gemini leads because a local turn costs 40-60 seconds, which in a browser
    reads as broken rather than slow, and the page has to be usable before it
    is interesting.
    """
    from advisor.config.settings import gemini_overrides  # noqa: PLC0415

    choices: list[tuple[str, str]] = []
    seen: set[str] = set()
    gemini = gemini_overrides()
    for model in (gemini["model"], gemini["fallback_model"]):
        if model and model not in seen:
            seen.add(model)
            choices.append((model, model_key("gemini", model)))
    running = bool(pulled_models())
    for model in local_models():
        if model in seen:
            continue
        seen.add(model)
        suffix = "(local)" if running else "(local, Ollama not running)"
        choices.append((f"{model}  {suffix}", model_key("ollama", model)))
    return choices


def default_model() -> str:
    choices = available_models()
    wanted = os.environ.get("ADVISOR_UI_PROVIDER", "gemini").lower()
    for _, key in choices:
        if split_key(key)[0] == wanted:
            return key
    return choices[0][1] if choices else ""


def _agent_for(key: str) -> tuple:
    """The agent for one model, and the settings it was built from.

    Every agent shares one checkpointer, so switching model mid-conversation
    keeps the conversation: the new model is handed the thread the old one
    built. That is what the switcher is for, and it is worth being explicit
    that the earlier turns in such a thread were produced by a different model
    under a different system prompt.
    """
    global _memory  # noqa: PLW0603
    if key not in _agents:
        from langgraph.checkpoint.memory import MemorySaver  # noqa: PLC0415

        from advisor.config.settings import gemini_overrides  # noqa: PLC0415

        if _memory is None:
            _memory = MemorySaver()
        provider, model = split_key(key)
        overrides: dict = {"provider": provider, "model": model}
        if provider == "gemini":
            # Keep the configured safety net, because the free tier returns 503
            # under load — unless the chosen model *is* the net, in which case
            # falling back somewhere else would contradict the choice.
            fallback = gemini_overrides()["fallback_model"]
            overrides["fallback_model"] = "" if fallback == model else fallback
        else:
            overrides["fallback_model"] = ""
        settings = load_settings(**overrides)
        _agents[key] = (
            build_agent(settings, system_prompt=prompt_for(settings.provider),
                        checkpointer=_memory),
            settings)
    return _agents[key]


def banner() -> str:
    """What the page is running, so a demo cannot misreport itself."""
    try:
        _, settings = _agent_for(default_model())
    except ConfigError as error:
        return f"**configuration problem** - {error}"
    return (f"input rail {'on' if settings.input_rail else 'off'} &middot; "
            f"output rail {'on' if settings.output_rail else 'off'} &middot; "
            f"step cap {settings.max_steps} &middot; "
            f"timeout {settings.request_timeout:.0f}s")


def thinking_markdown(steps, done: bool = False) -> str:
    """The opened thinking: what ran, in order, with its timings."""
    if not steps:
        return "_nothing ran_"
    marks = {"tool": "&rarr;", "model": "&#9881;", "rail": "&#9940;",
             "protocol": "!", "note": "!"}
    lines = []
    for step in steps:
        mark = "&#10007;" if not step.ok else marks.get(step.kind, "&middot;")
        timing = f"  `{step.seconds:.2f}s`" if step.seconds else ""
        lines.append(f"{mark} `{step.detail}`{timing}")
    if not done:
        lines.append("&middot; _working_")
    return "\n\n".join(lines)


def answer_markdown(turn: Turn) -> str:
    """Warnings first in red, then the answer, then what it rests on."""
    parts = [f'<div class="advisor-warning">{w}</div>' for w in turn.warnings]
    parts.append(turn.answer or "_no answer was produced_")
    if turn.sources:
        shown = "<br>".join(f"<code>{s}</code>" for s in turn.sources)
        parts.append(
            f'<div class="advisor-evidence"><strong>Answer rests on '
            f'{len(turn.sources)} source'
            f'{"s" if len(turn.sources) != 1 else ""}</strong><br>{shown}</div>')
    elif not turn.refused:
        parts.append('<div class="advisor-evidence">No document was retrieved '
                     'for this answer.</div>')
    return "\n\n".join(parts)


def content_of(message) -> str:
    """The text of a history entry.

    Gradio hands back plain dicts for messages the page already rendered, while
    the ones made here are ``ChatMessage`` objects. Both arrive in the same
    list, so neither form can be assumed.
    """
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(getattr(message, "content", ""))


def respond(question: str, history: list, thread: str,
            model: str = "") -> Iterator[list]:         # noqa: C901
    """One turn, yielding as the agent works.

    ``ask`` blocks, so it runs on a thread and reports through a queue. The
    generator drains the queue and re-yields the growing thinking, which is why
    the page shows the real sequence rather than a spinner.
    """
    import gradio as gr  # noqa: PLC0415

    question = (question or "").strip()
    if not question:
        return

    try:
        agent, settings = _agent_for(model or default_model())
    except ConfigError as error:
        yield [*history, gr.ChatMessage(role="assistant", content=f"**{error}**")]
        return

    events: queue.Queue = queue.Queue()
    box: dict = {}

    def work() -> None:
        try:
            box["answer"] = agent.ask(question, thread_id=thread)
        except Exception as error:                      # noqa: BLE001
            box["error"] = error
        finally:
            events.put(None)

    live: list[str] = []
    thinking = gr.ChatMessage(
        role="assistant", content="_waiting for the model_",
        metadata={"title": "Thinking...", "status": "pending"})
    history = [*history, thinking]
    yield history

    with _lock:
        agent.on_event = lambda kind, detail: events.put((kind, detail))
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        try:
            while True:
                event = events.get()
                if event is None:
                    break
                kind, detail = event
                if kind in SHOWN:
                    live.append(f"&middot; `{detail}`")
                    thinking.content = ("\n\n".join(live)
                                        + "\n\n&middot; _working_")
                    yield history
            worker.join()
        finally:
            agent.on_event = lambda kind, detail: None

    if "error" in box:
        from advisor.errors import explain_provider_error  # noqa: PLC0415

        thinking.metadata = {"title": "Failed", "status": "done"}
        thinking.content = "\n\n".join(live) or "_nothing ran_"
        history.append(gr.ChatMessage(
            role="assistant",
            content=f'<div class="advisor-warning">'
                    f'{explain_provider_error(box["error"], settings)}</div>'))
        yield history
        return

    turn = present(box["answer"])
    # Which model answered belongs on the collapsed row once there is a
    # choice: a transcript that mixes two models and says so nowhere is not
    # evidence of anything.
    thinking.metadata = {"title": f"{settings.model} - {turn.summary}",
                         "status": "done"}
    thinking.content = thinking_markdown(turn.steps, done=True)
    history.append(gr.ChatMessage(role="assistant",
                                  content=answer_markdown(turn)))
    yield history


def answer_turn(history: list, thread: str,
                model: str = "") -> Iterator[list]:
    """Answer the question already showing at the end of the history."""
    if not history:
        return
    yield from respond(content_of(history[-1]), history, thread, model)


def build() -> object:
    """The page."""
    import gradio as gr  # noqa: PLC0415

    with gr.Blocks(title="ADvisor") as page:
        gr.Markdown(INTRO)
        gr.Markdown(banner())

        thread = gr.State(lambda: f"ui-{uuid.uuid4().hex[:12]}")
        # Gradio 6 dropped `type`: messages are the only form. sanitize_html
        # stays off because the warnings and the evidence block are HTML this
        # file writes, not anything a model produced.
        chat = gr.Chatbot(height=560, show_label=False, sanitize_html=False,
                          render_markdown=True, group_consecutive_messages=False)
        with gr.Row(equal_height=True):
            box = gr.Textbox(placeholder="Ask about a directive, an aircraft, "
                                         "or the AD policy",
                             show_label=False, autofocus=True,
                             submit_btn=True, scale=5)
            model = gr.Dropdown(choices=available_models(),
                                value=default_model(), show_label=False,
                                container=False, scale=2, interactive=True)
        with gr.Row():
            gr.Examples(EXAMPLES, inputs=box, label="Try")
            clear = gr.Button("New conversation", scale=0)

        def submitted(question: str, history: list):
            """Show the question at once; the answer follows in answer_turn."""
            question = (question or "").strip()
            if not question:
                return "", history
            return "", [*history, gr.ChatMessage(role="user",
                                                content=question)]

        box.submit(submitted, [box, chat], [box, chat], queue=False).then(
            answer_turn, [chat, thread, model], [chat])

        def restart():
            """A new thread id, so the agent does not carry the old subject."""
            return [], f"ui-{uuid.uuid4().hex[:12]}"

        clear.click(restart, None, [chat, thread], queue=False)
    return page
