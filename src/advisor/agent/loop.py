"""The agent loop: decide which tools to call, then answer from what they said.

Everything before this returns passages, records or arithmetic. This is the
first part that decides anything — which tool to ask, in what order, and when
it has enough.

**The step cap is an answer, not a crash.** A model that keeps calling tools
has to stop somewhere, and stopping silently leaves the caller with an empty
reply they cannot distinguish from "nothing found". On reaching the cap the
loop says so, in words, and reports what it did manage to gather.

**A tool failure is a turn, not an end.** The tools were built to return
``ok: false`` rather than raise precisely so the model can read the failure and
try something else — an unknown tail number comes back naming the tails that
exist, and the model is expected to use that.

**An answer composed without any tool call is marked.** It is fluent and
unsourced, which is the worst output this system can produce, and T-43's output
rail needs to know. The loop records it rather than judging it.

The model is whatever ``build_chat_model`` returned. Nothing here knows whether
that is Gemini or a local Ollama process.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, StateGraph

from advisor.agent import protocol
from langgraph.graph.message import add_messages

from advisor.agent.bindings import read_tool_output
from advisor.agent.budget import advice, measure
from advisor.agent.trace import ModelCall, finish_reason_of, tokens_of

DEFAULT_MAX_STEPS = 6

EMPTY_REPLY = (
    "I did not produce an answer. {calls} tool call(s) ran and these failed: "
    "{failed}. Nothing here is a finding — ask again, and if a tool is failing "
    "the trace will say which."
)

STEP_CAP_REPLY = (
    "I stopped after {steps} tool calls without reaching an answer. "
    "What I gathered is below; treat it as incomplete and check it against "
    "the directive itself."
)


@dataclass
class ToolCallRecord:
    """One tool call, as the trace will need it (T-44)."""

    step: int
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    seconds: float = 0.0
    citations: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)


@dataclass
class AgentAnswer:
    """What the loop produced, and how."""

    text: str
    steps: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    stopped_at_cap: bool = False
    over_budget: bool = False
    #: A tool call that arrived as text instead of as a call. See
    #: advisor.agent.protocol: these are not wrong answers, they are calls the
    #: runtime did not hear, and the eval counts them separately.
    protocol_notes: list[str] = field(default_factory=list)
    model_calls: list = field(default_factory=list)
    failed: str = ""
    refused_by_rail: bool = False
    rail_intent: str = ""
    rail_seconds: float = 0.0
    output_violations: list = field(default_factory=list)
    #: The warnings in full, as data. ``text`` carries them too, prepended by
    #: ``output_rail.annotate``, because a terminal has nowhere else to put
    #: them. Anything with somewhere else — a page that can colour them and set
    #: them above the answer — needs them apart from the prose, and recovering
    #: them by parsing "!! " back out of the text would be guessing at a format
    #: this file controls.
    rail_warnings: list = field(default_factory=list)
    # Which model actually answered. The configured one may have been
    # refused and the fallback used instead, and an answer from a different
    # model than the one named is a fact the trace has to carry.
    model_used: str = ""
    used_fallback: bool = False
    seconds: float = 0.0
    messages: list = field(default_factory=list)

    @property
    def model_seconds(self) -> float:
        """Time spent waiting on the provider, as against local retrieval."""
        return round(sum(c.seconds for c in self.model_calls), 3)

    @property
    def tool_seconds(self) -> float:
        return round(sum(c.seconds for c in self.tool_calls), 3)

    @property
    def used_tools(self) -> bool:
        return bool(self.tool_calls)

    @property
    def answered_without_evidence(self) -> bool:
        """Composed from the model alone. T-43 decides what to do about it.

        A rail refusal is excluded: that text came from the rail, not from a
        model inventing an answer, and treating it as unsourced would mark
        every correct refusal as a fault.
        """
        if self.refused_by_rail:
            return False
        return not self.tool_calls and bool(self.text.strip())

    @property
    def citations(self) -> list[str]:
        seen: list[str] = []
        for call in self.tool_calls:
            for citation in call.citations:
                if citation not in seen:
                    seen.append(citation)
        return seen

    @property
    def failed_calls(self) -> list[ToolCallRecord]:
        return [c for c in self.tool_calls if not c.ok]


class AgentState(TypedDict):
    """What survives between nodes of one run."""

    messages: Annotated[Sequence[AnyMessage], add_messages]
    steps: int
    stopped_at_cap: bool
    over_budget: bool
    repairs: int
    rejected: int
    protocol_notes: list[str]


#: Failures where no tool ran: the name did not exist, or the arguments were
#: rejected before the function was entered. Nothing was searched, nothing was
#: read, and nothing came back — so there is nothing to charge a step for.
#:
#: Not in this list, deliberately: ``unknown_tail_number`` and anything else a
#: tool returns after running. Looking an aircraft up and not finding it is a
#: result, and a real one.
DID_NO_WORK = ("unknown_tool", "invalid_arguments")

#: How many rejected calls a run may make before it is stopped. Not charging
#: them a step removes the only thing that was ending such a run: with
#: ``count_from='last_flight'`` repeated four times, nemotron-3-nano showed a
#: model will repeat a rejected call verbatim however often it is corrected.
MAX_REJECTED = 4

REJECTED_REPLY = (
    "I could not call a tool correctly. {count} call(s) were rejected before "
    "running: {detail}. The arguments were wrong, not the question — ask again, "
    "and the trace names the tool and what it objected to."
)


def _did_no_work(message) -> str:
    """The error code of a call that never ran, or an empty string."""
    try:
        payload = json.loads(_text_of(message) or "{}")
    except (ValueError, TypeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error", "")
    return error if error in DID_NO_WORK else ""


def _clean_args(args):
    """Tool arguments with their padding removed.

    nemotron-3-nano called a tool with ``ad_number='  \n2020-0227R1  '`` and
    every other argument likewise wrapped in spaces and newlines. A registry
    lookup or an ad_number filter matches exactly, so padding turns a correct
    call into a miss that reads like the record not existing.

    Only whitespace at the ends is touched. Nothing inside a value is altered:
    a query is the model's wording and not this function's business.
    """
    if isinstance(args, dict):
        return {k: _clean_args(v) for k, v in args.items()}
    if isinstance(args, list):
        return [_clean_args(v) for v in args]
    if isinstance(args, str):
        return args.strip()
    return args


def _citations_of(payload: dict) -> list[str]:
    """Whatever in a tool's answer identifies a source."""
    data = payload.get("data")
    if isinstance(data, list):
        return [row.get("citation") for row in data
                if isinstance(row, dict) and row.get("citation")]
    if isinstance(data, dict) and data.get("ad_number"):
        return [f"AD {data['ad_number']}"]
    if isinstance(data, dict) and data.get("tail_number"):
        # The fleet registry is a source like any other, and said so nowhere:
        # every correct answer about an aircraft's hours or serial was recorded
        # with no citation at all, and the output rail then called it uncited.
        as_of = data.get("as_of")
        return [f"{data['tail_number']} (fleet registry"
                + (f", as of {as_of})" if as_of else ")")]
    return []


# A passage is kept whole: a faithfulness judgment compares an answer against
# what the model was given, and a truncated passage would convict it of
# inventing a clause that was cut off here. The cap is a guard against a
# pathological chunk, not a budget.
MAX_EVIDENCE_CHARS = 6000


def _evidence_of(payload: dict) -> list[dict]:
    """The text a tool put in front of the model.

    The trace recorded which sources a call cited and never what they said, so
    a finished run could not be read for whether its answer followed from its
    evidence. Re-retrieving the passages later would reproduce what the index
    holds now rather than what the model saw, which is a different question.
    """
    data = payload.get("data")
    found: list[dict] = []

    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            text = str(row.get("text") or "")
            if not text.strip():
                continue
            found.append({
                "citation": row.get("citation") or "",
                "text": text[:MAX_EVIDENCE_CHARS],
                "chunk_id": row.get("chunk_id") or "",
            })
        return found

    if isinstance(data, dict):
        # A registry row or a calculation is evidence as much as a passage is:
        # "41 280 flight hours" and "due by 2028-01-28" are claims that rest on
        # something, and a judge cannot check them against nothing.
        rendered = json.dumps(data, ensure_ascii=False, default=str,
                              sort_keys=True)
        message = str(payload.get("message") or "")
        return [{
            "citation": (_citations_of(payload) or [payload.get("tool", "")])[0],
            "text": (f"{message}\n\n{rendered}" if message
                     else rendered)[:MAX_EVIDENCE_CHARS],
            "chunk_id": "",
        }]

    return found


class Agent:
    """A tool loop over one chat model."""

    def __init__(self, model=None, tools=None, system_prompt: str = "",
                 max_steps: int = DEFAULT_MAX_STEPS, checkpointer=None,
                 on_event=None, context_window: int = 0, provider: str = "",
                 input_rail=None, output_rail: bool = False):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.tools = list(tools or [])
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        # 0 disables the check: a window nobody stated cannot be checked
        # against, and guessing one would reject requests that would have
        # worked.
        self.context_window = context_window
        self.provider = provider
        # Checked before anything else runs. A question outside the subject
        # should cost nothing — not a model call, not a retrieval.
        self.input_rail = input_rail
        # Checked after the run, against the run: whether the answer is
        # supported by what actually happened.
        self.output_rail = output_rail
        # A run makes several network calls and loads two local models on its
        # first search. Without progress, a slow step and a hung one look the
        # same from outside.
        self.on_event = on_event or (lambda kind, detail: None)
        self._by_name = {t.name: t for t in self.tools}
        # Set here as well as in ask(): a node must never meet it missing.
        self._calls: list[ToolCallRecord] = []
        self.model = model.bind_tools(self.tools) if (model and self.tools) else model
        self.graph = self._build(checkpointer)

    # -- graph ------------------------------------------------------------

    def _build(self, checkpointer):
        graph = StateGraph(AgentState)
        graph.add_node("model", self._call_model)
        graph.add_node("tools", self._call_tools)
        graph.set_entry_point("model")
        graph.add_node("repair", self._repair)
        graph.add_conditional_edges("model", self._next,
                                    {"tools": "tools", "repair": "repair",
                                     END: END})
        graph.add_conditional_edges("repair", self._after_repair,
                                    {"tools": "tools", "model": "model",
                                     END: END})
        graph.add_edge("tools", "model")
        return graph.compile(checkpointer=checkpointer)

    #: How many times a malformed call is answered with a correction before the
    #: run gives up. Each one costs a model call, so this is small; the step cap
    #: bounds it as well.
    MAX_REPAIRS = 2

    #: Mirrored from the module so one agent can be given a different bound.
    MAX_REJECTED = MAX_REJECTED

    def _next(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            # A message with no parsed call is usually the answer. Sometimes it
            # is a call the runtime failed to parse, which is not an answer at
            # all — see advisor.agent.protocol.
            if protocol.looks_like_a_tool_call(_text_of(last)):
                if state["steps"] >= self.max_steps:
                    return END
                return "repair"
            return END
        if state["steps"] >= self.max_steps:
            # The cap is reached *before* running more tools, so the model gets
            # a turn to answer from what it already has.
            return END
        return "tools"

    def _repair(self, state: AgentState) -> dict:
        """A tool call that arrived as text: run it, or ask for it again.

        Rescuing is preferred because the model already chose the tool and its
        arguments, and asking again spends a model call to get back what is
        sitting in front of us. It is only possible when the call is whole.
        """
        last = state["messages"][-1]
        text = _text_of(last)
        notes = list(state.get("protocol_notes") or [])

        rescued = protocol.salvage(text, set(self._by_name))
        if rescued:
            self.on_event("protocol",
                          f"rescued {len(rescued)} call(s) written as text")
            notes.append(f"{protocol.RESCUED}: "
                         + ", ".join(c["name"] for c in rescued))
            # Stand the message up as the call it was meant to be, so the tool
            # node runs it exactly as if the runtime had parsed it.
            repaired = AIMessage(content="", tool_calls=rescued)
            return {"messages": [repaired], "protocol_notes": notes}

        attempts = int(state.get("repairs") or 0) + 1
        if attempts > self.MAX_REPAIRS:
            self.on_event("protocol", "gave up after malformed calls")
            notes.append(protocol.GAVE_UP)
            return {"repairs": attempts, "protocol_notes": notes,
                    "messages": [HumanMessage(content=protocol.RETRY)]}

        self.on_event("protocol",
                      f"malformed call ({protocol.why(text)}), asking again "
                      f"({attempts}/{self.MAX_REPAIRS})")
        notes.append(f"{protocol.why(text)} (attempt {attempts})")
        return {"repairs": attempts, "protocol_notes": notes,
                "messages": [HumanMessage(content=protocol.RETRY)]}

    def _after_repair(self, state: AgentState) -> str:
        """Where a repair goes: to the tools if it was rescued, else back to the
        model with the correction, unless the attempts are spent."""
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if int(state.get("repairs") or 0) > self.MAX_REPAIRS:
            return END
        return "model"

    #: What an earlier turn's tool result is reduced to. The sources stay,
    #: because the model needs to know what has already been looked up; the
    #: passages go, because it has already read them and written an answer from
    #: them.
    EARLIER_RESULT = ('{{"tool": "{tool}", "from_an_earlier_turn": true, '
                      '"sources": {sources}, "note": "Passages omitted. Search '
                      'again if you need the text."}}')

    def _for_the_model(self, messages: list) -> list:
        """The conversation as it is sent, with old tool payloads trimmed.

        Every turn re-sends every earlier turn in full, and a
        ``search_directives`` result is five passages. By the third turn of a
        conversation most of the prompt is passages the model has already read
        and already answered from, each one re-encoded at about one token per
        four characters and paid for again in prompt evaluation.

        **This turn's results are untouched.** Only results from before the
        last question are reduced, and they keep their sources, so the model can
        still see what has been looked up and ask again if it needs the text.

        The messages in the checkpointer are not altered. The conversation
        keeps its evidence — ``_thread_citations`` and ``_thread_tools`` read it
        — and only what goes to the provider is lighter.
        """
        last_question = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1)

        trimmed = []
        for index, message in enumerate(messages):
            if index > last_question or not isinstance(message, ToolMessage):
                trimmed.append(message)
                continue
            try:
                payload = json.loads(_text_of(message) or "{}")
            except (ValueError, TypeError):
                trimmed.append(message)
                continue
            sources = _citations_of(payload) if isinstance(payload, dict) else []
            # A ToolMessage answers a tool call by id, and removing it would
            # leave a call unanswered. The message stays; its content shrinks.
            trimmed.append(ToolMessage(
                content=self.EARLIER_RESULT.format(
                    tool=getattr(message, "name", "") or "unknown",
                    sources=json.dumps(sources[:8], ensure_ascii=False)),
                tool_call_id=getattr(message, "tool_call_id", "") or "",
                name=getattr(message, "name", "") or "unknown"))
        return trimmed

    def _call_model(self, state: AgentState) -> dict:
        self.on_event("model", f"thinking (step {state['steps']})")
        messages = self._for_the_model(list(state["messages"]))
        if self.system_prompt and not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=self.system_prompt), *messages]

        # Checked before sending, never after. An over-long prompt is not
        # rejected by most runtimes — it is truncated from the front, removing
        # the system prompt and the tool schemas, after which the model stops
        # following instructions it can no longer see and nothing reports it.
        if int(state.get("rejected") or 0) > self.MAX_REJECTED:
            # The step cap used to end this. It no longer can, because a
            # rejected call costs no step, so the bound lives here.
            failed = sorted({c.name for c in self._calls
                             if c.error in DID_NO_WORK})
            self.on_event("rejected", "giving up")
            return {"messages": [AIMessage(content=REJECTED_REPLY.format(
                count=state.get("rejected"),
                detail=", ".join(failed) or "a tool call"))]}

        if self.context_window:
            budget = measure(messages, self.tools, self.system_prompt,
                             self.context_window)
            if not budget.fits:
                self.on_event("budget", f"too large: {budget.explain()}")
                return {"messages": [AIMessage(content=advice(budget,
                                                              self.provider))],
                        "over_budget": True}

        # Timed and recorded separately from tool calls: waiting on a provider
        # and waiting on local retrieval have different causes and different
        # fixes, and a single total cannot tell them apart.
        started = time.time()
        try:
            reply = self.model.invoke(messages)
        except Exception as error:                      # noqa: BLE001
            self._model_calls.append(ModelCall(
                step=state["steps"], model=self._model_used(),
                seconds=round(time.time() - started, 3),
                failed=f"{type(error).__name__}: {error}"))
            raise

        # When the primary was refused, its failed attempt is recorded as its
        # own call. Otherwise one long entry is attributed to the fallback and
        # a primary that times out slowly reads as a slow fallback.
        #
        # Its seconds come out of the successful call's, which measured both:
        # counting the refusal twice made the model time of a run exceed the
        # run's own wall time, in ten of fifty-five runs. The fix for one
        # misattribution caused another.
        elapsed = time.time() - started
        attempt = getattr(self.model, "last_primary_failure", None)
        if attempt:
            self._model_calls.append(ModelCall(
                step=state["steps"], model=attempt["model"],
                seconds=attempt["seconds"], failed=attempt["error"]))
            self.model.last_primary_failure = None
            elapsed = max(0.0, elapsed - attempt["seconds"])

        self._model_calls.append(ModelCall(
            step=state["steps"],
            model=self._model_used(),
            seconds=round(elapsed, 3),
            tool_calls_requested=[c.get("name", "")
                                  for c in (getattr(reply, "tool_calls", None) or [])],
            finish_reason=finish_reason_of(reply),
            **tokens_of(reply),
        ))
        return {"messages": [reply]}

    def _call_tools(self, state: AgentState) -> dict:
        """Run the calls the model asked for.

        A call rejected before it ran costs no step. Six invalid attempts at
        ``compute_compliance`` once consumed a cap of six, and the turn ended
        with no answer although the directive and the aircraft had both been
        read: one wrong argument spent a budget meant for work.

        They are counted instead, and ``MAX_REJECTED`` ends a run that cannot
        get a call right, because the step cap is no longer doing it.
        """
        last = state["messages"][-1]
        step = state["steps"]
        rejected = int(state.get("rejected") or 0)
        produced: list[AnyMessage] = []

        for call in last.tool_calls:
            message = self._run_one(call, step + 1)
            produced.append(message)
            why = _did_no_work(message)
            if why:
                rejected += 1
                self.on_event(
                    "rejected",
                    f"{call.get('name', '?')} {why} "
                    f"({rejected}/{self.MAX_REJECTED}), no step charged")
            else:
                step += 1
        return {"messages": produced, "steps": step, "rejected": rejected}

    def _run_one(self, call: dict, step: int) -> ToolMessage:
        name = call.get("name", "")
        tool = self._by_name.get(name)
        started = time.time()

        self.on_event("tool", f"{name}({_short(call.get('args', {}))})")
        if tool is None:
            # A model can hallucinate a tool name. Telling it which exist is
            # recoverable; raising is not.
            payload = {
                "tool": name, "ok": False, "error": "unknown_tool",
                "message": f"There is no tool called {name!r}. "
                           f"Available: {', '.join(sorted(self._by_name))}.",
            }
        else:
            try:
                payload = read_tool_output(
                    tool.invoke(_clean_args(call.get("args", {}) or {})))
            except Exception as error:                      # noqa: BLE001
                # build_tools() already wraps every tool, so this should be
                # unreachable. It is here because "every tool is wrapped" is an
                # invariant nothing enforces, and one escaping exception ends
                # the whole run.
                payload = {
                    "tool": name, "ok": False, "error": "tool_raised",
                    "message": f"{name} raised {type(error).__name__}: {error}",
                }

        elapsed = time.time() - started
        self.on_event(
            "tool_done",
            f"{name} {'ok' if payload.get('ok', True) else payload.get('error')}"
            f" in {elapsed:.1f}s")
        self._record(step, name, _clean_args(call.get("args", {}) or {}),
                     payload, elapsed)
        return ToolMessage(content=json.dumps(payload, ensure_ascii=False,
                                              default=str),
                           tool_call_id=call.get("id", f"{name}-{step}"),
                           name=name or "unknown")

    def _record(self, step, name, args, payload, seconds) -> None:
        self._calls.append(ToolCallRecord(
            step=step, name=name, arguments=args,
            ok=bool(payload.get("ok", True)),
            error=payload.get("error", ""),
            seconds=seconds,
            citations=_citations_of(payload),
            evidence=_evidence_of(payload)))

    # -- running ----------------------------------------------------------

    def _subject_context(self, thread_id: str | None) -> str:
        """The questions already asked in this conversation, for the rail.

        Read from the checkpointer rather than kept on the side, so it is the
        conversation the agent actually has. Only the rail's ``subject_of`` is
        applied to it, which takes identifiers and nothing else.

        Every earlier question is joined, not only the last: a conversation
        often names the aircraft once and then talks about it for several turns,
        and taking only the previous turn loses the subject as soon as one turn
        goes by without repeating it.
        """
        if not thread_id or self.graph is None:
            return ""
        try:
            state = self.graph.get_state(
                {"configurable": {"thread_id": thread_id}})
            messages = (getattr(state, "values", None) or {}).get("messages", [])
        except Exception:                                   # noqa: BLE001
            # A checkpointer that cannot be read must not refuse the question.
            return ""
        asked = [_text_of(m) for m in messages
                 if isinstance(m, HumanMessage)]
        return " ".join(t for t in asked if t)

    def _thread_citations(self, thread_id: str | None) -> list[str]:
        """What earlier turns of this conversation retrieved.

        Recovered from the tool messages the checkpointer holds, so it is the
        evidence the conversation actually has rather than a tally kept beside
        it. A turn that answers from the passage a previous turn fetched is
        resting on a document that was read, and the output rail needs to know
        that before it calls the reference unsourced.
        """
        if not thread_id or self.graph is None:
            return []
        try:
            state = self.graph.get_state(
                {"configurable": {"thread_id": thread_id}})
            messages = (getattr(state, "values", None) or {}).get("messages", [])
        except Exception:                                   # noqa: BLE001
            return []

        found: list[str] = []
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            try:
                payload = json.loads(_text_of(message) or "{}")
            except (ValueError, TypeError):
                continue
            if isinstance(payload, dict):
                found.extend(_citations_of(payload))
        return found

    def _thread_tools(self, thread_id: str | None) -> set[str]:
        """Which tools have run anywhere in this conversation.

        A group read from the registry two turns ago is still read, so the
        checks that require a call are satisfied by the conversation rather
        than by the turn. The turn alone was the wrong scope for citations and
        is the wrong scope here for the same reason.
        """
        if not thread_id or self.graph is None:
            return set()
        try:
            state = self.graph.get_state(
                {"configurable": {"thread_id": thread_id}})
            messages = (getattr(state, "values", None) or {}).get("messages", [])
        except Exception:                                   # noqa: BLE001
            return set()
        return {m.name for m in messages
                if isinstance(m, ToolMessage) and getattr(m, "name", "")}

    def ask(self, question: str, thread_id: str | None = None) -> AgentAnswer:
        """Answer one question, optionally within a continuing conversation."""
        if not (question or "").strip():
            return AgentAnswer(text="No question was asked.")

        self._calls: list[ToolCallRecord] = []
        self._model_calls: list[ModelCall] = []

        # A question is a run. Whether the fallback answered is a fact about
        # this question, and the wrapper kept it across all of them.
        start_run = getattr(self.model, "start_run", None)
        if callable(start_run):
            start_run()

        started = time.time()

        if self.input_rail is not None:
            decision = self.input_rail.check(
                question, context=self._subject_context(thread_id))
            if decision.refused:
                # Nothing ran: no model call, no retrieval. The refusal says
                # what the system does cover so the question can be rephrased.
                self.on_event("rail", f"refused: {decision.intent}")
                return AgentAnswer(
                    text=decision.message,
                    seconds=round(time.time() - started, 3),
                    refused_by_rail=True,
                    rail_intent=decision.intent,
                    rail_seconds=decision.seconds,
                )
            rail_seconds = decision.seconds
            rail_intent = decision.intent
        else:
            rail_seconds, rail_intent = 0.0, ""
        config = {"configurable": {"thread_id": thread_id}} if thread_id else {}

        state = self.graph.invoke(
            {"messages": [HumanMessage(content=question)], "steps": 0,
             "stopped_at_cap": False, "over_budget": False,
             "repairs": 0, "rejected": 0, "protocol_notes": []},
            config={**config, "recursion_limit": self.max_steps * 2 + 10})

        messages = list(state["messages"])
        last = messages[-1]
        stopped = bool(getattr(last, "tool_calls", None))

        text = _text_of(last)
        if not text.strip() and not stopped:
            # The model returned nothing. In a chat turn after an unknown_tool
            # error it spent 138 seconds and produced an empty string, which was
            # handed back as the answer. Silence is not an answer, and an
            # engineer reading a blank reply cannot tell it from a system that
            # is still working.
            rejected = [c for c in self._calls if c.error in DID_NO_WORK]
            if rejected:
                # The likelier story by far, and the one the old wording hid:
                # "I did not produce an answer" reads as the model having
                # nothing to say, when it had plenty and could not spell one
                # argument. Four rejections then an empty reply is how this
                # ends, because the model gives up before MAX_REJECTED does.
                text = REJECTED_REPLY.format(
                    count=len(rejected),
                    detail=", ".join(sorted({c.name for c in rejected})))
            else:
                text = EMPTY_REPLY.format(
                    calls=len(self._calls),
                    failed=", ".join(sorted({c.name for c in self._calls
                                             if not c.ok})) or "none")
        if stopped:
            # The model still wanted tools when the cap was reached. Say so,
            # rather than returning its empty final message.
            text = STEP_CAP_REPLY.format(steps=state["steps"])

        answer = AgentAnswer(
            text=text,
            steps=state["steps"],
            over_budget=bool(state.get("over_budget")),
            model_used=self._model_used(),
            used_fallback=bool(getattr(self.model, "used_fallback", False)),
            tool_calls=list(self._calls),
            model_calls=list(self._model_calls),
            stopped_at_cap=stopped,
            protocol_notes=list(state.get("protocol_notes") or []),
            rail_intent=rail_intent,
            rail_seconds=rail_seconds,
            seconds=time.time() - started,
            messages=messages,
        )

        if self.output_rail:
            # Checked against the run rather than against the wording: whether
            # the calculator ran is a fact about what happened, not something
            # to infer from a sentence.
            from advisor.rails import output_rail  # noqa: PLC0415

            verdict = output_rail.check(
                answer,
                earlier_citations=self._thread_citations(thread_id),
                earlier_tools=self._thread_tools(thread_id))
            if verdict.flagged:
                self.on_event("output_rail", ", ".join(verdict.violations))
                answer.output_violations = list(verdict.violations)
                answer.rail_warnings = list(verdict.warnings)
                answer.text = output_rail.annotate(answer.text, verdict)
        return answer


    def _model_used(self) -> str:
        """The model that answered, which is not always the one configured."""
        model = self.model
        if getattr(model, "used_fallback", False):
            return getattr(model, "fallback_name", "")
        return (getattr(model, "primary_name", "")
                or getattr(model, "model", "")
                or getattr(getattr(model, "bound", None), "model", ""))


    def partial(self, question: str, error: Exception) -> AgentAnswer:
        """What the run managed before it died.

        A run that fails is the one you most want evidence about, and until
        now it left none: the error was printed and the calls already recorded
        were thrown away. The answer text carries the error so a trace of a
        failed run says what killed it.
        """
        return AgentAnswer(
            text=f"The run failed: {type(error).__name__}: {error}",
            steps=len(self._calls),
            tool_calls=list(self._calls),
            model_calls=list(self._model_calls),
            model_used=self._model_used(),
            used_fallback=bool(getattr(self.model, "used_fallback", False)),
            failed=f"{type(error).__name__}: {error}",
        )


def _short(args: dict, limit: int = 60) -> str:
    rendered = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
    return rendered if len(rendered) <= limit else rendered[:limit] + "..."


def _text_of(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    # Some providers return a list of content blocks.
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part)
                       for part in content)
    return str(content)


def _rail_for(settings):
    """The input rail, when configured. Imported here so a run with the rail
    off pays neither NeMo's import nor its embedding model."""
    if not getattr(settings, "input_rail", False):
        return None
    from advisor.rails.input_rail import InputRail  # noqa: PLC0415

    return InputRail()


def build_agent(settings=None, system_prompt: str = "", tools=None,
                checkpointer=None, on_event=None, input_rail=None) -> Agent:
    """An agent wired to the configured provider.

    Imported lazily so that importing this module costs nothing: a test with a
    stub model must not load a provider SDK.
    """
    from advisor.agent.bindings import build_tools  # noqa: PLC0415
    from advisor.config import build_chat_model, load_settings  # noqa: PLC0415

    settings = settings or load_settings()
    return Agent(
        model=build_chat_model(settings),
        tools=tools if tools is not None else build_tools(),
        system_prompt=system_prompt,
        max_steps=settings.max_steps,
        checkpointer=checkpointer,
        on_event=on_event,
        context_window=settings.context_window,
        provider=settings.provider,
        input_rail=_rail_for(settings) if input_rail is None else input_rail,
        output_rail=getattr(settings, "output_rail", False),
    )
