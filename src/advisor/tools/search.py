"""search_directives and search_policy.

Thin over the retrieval interface from T-25b, which already filters, excludes
superseded ADs by default, labels the ones it returns and formats citations.
What these add is the shape an agent can use.

**The two tools answer superficially similar questions**, and the agent chooses
between them from their descriptions alone. "What is the inspection interval?"
could be an AD or the manual depending on whether the asker means the regulatory
requirement or how this organisation plans it. So each description says when
*not* to use the tool, which is the part a model actually needs to tell them
apart.

**A superseded result carries its label into the agent's context**, not just a
boolean. The flag is invisible to a model composing an answer; the sentence is
not.
"""

from __future__ import annotations

from typing import Any

from advisor.tools.results import ToolResult

DIRECTIVES = "search_directives"
POLICY = "search_policy"
DEFAULT_RESULTS = 5
MAX_RESULTS = 20

SEARCH_DIRECTIVES_DESCRIPTION = """\
Search EASA Airworthiness Directives for the ATR 72 and A320 families.

Use for: what a directive requires, which aircraft it applies to, its compliance
times and effective date, and whether a specific AD or Service Bulletin is
mentioned.

Do NOT use for: how this organisation plans, defers or records AD work — that is
the maintenance policy manual, and search_policy covers it. Do not use it to ask
whether a particular aircraft is affected; that needs the aircraft's serial
number and mods from get_aircraft, read against the applicability text this tool
returns.

Superseded directives are excluded unless include_superseded is true, and any
that are returned carry a label saying so. A superseded AD imposes no current
requirement.
"""

SEARCH_POLICY_DESCRIPTION = """\
Search the internal maintenance policy manual (MPM-AD) — the organisation's own
rules for complying with Airworthiness Directives.

Use for: planning buffers, deferral authority, escalation, how non-applicability
must be evidenced, what records are kept, and which role approves what.

Do NOT use for: what any directive requires. The manual never states an AD's
compliance time; where the two differ the AD prevails (§6.1). Use
search_directives for the requirement itself, and this tool for how the
organisation schedules it.

This manual is internal practice. It can be stricter than an AD but never laxer.
"""


_SHARED: dict[str, Any] = {}


def shared_retriever():
    """One retriever for the process, built on first use.

    Constructing a new one per call reloads e5 and the cross-encoder from disk
    every time: measured at 12.3s then 5.3s for two searches in a single
    question. They are the same weights, so they are loaded once.

    Still lazy — an agent that never searches pays nothing — which is why this
    import is inside the function rather than at module scope.
    """
    if "retriever" not in _SHARED:
        from advisor.retrieval.retriever import Retriever  # noqa: PLC0415

        _SHARED["retriever"] = Retriever()
    return _SHARED["retriever"]


def reset_shared_retriever() -> None:
    """Drop the cached retriever. For tests, and after rebuilding an index."""
    _SHARED.pop("retriever", None)


def _run(tool: str, retriever, query: str, description: str,
         k: int, **kwargs) -> ToolResult:
    """Shared body: validate, search, shape the answer."""
    if not (query or "").strip():
        return ToolResult.failed(
            tool, "empty_query", f"{tool} needs something to search for.")

    if not isinstance(k, int) or k < 1:
        return ToolResult.failed(
            tool, "invalid_result_count",
            f"k must be a positive whole number, not {k!r}.")
    k = min(k, MAX_RESULTS)

    from advisor.retrieval.retriever import FilterError  # noqa: PLC0415

    retriever = retriever or shared_retriever()
    try:
        results = getattr(retriever, _method(tool))(query, k=k, **kwargs)
    except FilterError as error:
        # A filter that cannot match returns nothing, which reads as "no such
        # document". That is a malformed request, not an empty answer.
        return ToolResult.failed(tool, "invalid_filter", str(error))
    except FileNotFoundError as error:
        return ToolResult.failed(
            tool, "index_missing",
            f"The search index has not been built: {error}")

    if not results:
        return ToolResult.empty(
            tool, f"Nothing in the corpus matches {query!r}"
                  f"{_describe(kwargs)}. This means no passage was found, "
                  f"not that no requirement exists.")

    answer = ToolResult(tool=tool, data=[_present(r) for r in results])
    answer.notes = [r.label for r in results if r.label]
    return answer


def _method(tool: str) -> str:
    return "search_policy" if tool == POLICY else "search_directives"


def _describe(kwargs: dict[str, Any]) -> str:
    active = {k: v for k, v in kwargs.items() if v not in (None, False)}
    return f" with {active}" if active else ""


def _present(result) -> dict[str, Any]:
    """One passage, as the agent should see it."""
    return {
        "citation": result.citation,
        "text": result.text,
        "ad_number": result.ad_number,
        "section": result.section,
        "type_family": result.metadata.get("type_family"),
        "effective_date": result.metadata.get("effective_date") or None,
        "superseded": result.superseded,
        "superseded_by": result.superseded_by or None,
        "label": result.label or None,
        "source_pdf": result.metadata.get("source_pdf"),
        "chunk_id": result.chunk_id,
    }


def search_directives(query: str = "", aircraft_type: str | None = None,
                      target: str | None = None,
                      ad_number: str | None = None,
                      include_superseded: bool = False,
                      k: int = DEFAULT_RESULTS,
                      retriever=None) -> ToolResult:
    """Search Airworthiness Directives. Never returns the policy manual.

    ``ad_number`` is the one argument a search cannot do without when the
    question names a directive. The AD number appears only in that AD's header
    chunk — the page-header repeats are stripped from the body — so a query of
    the number alone retrieves the header and nothing else, however many times
    it is asked. Naming the AD selects its sections directly.
    """
    filters = {"ad_number": ad_number} if ad_number else None

    # Naming a directive and asking for nothing in particular is a real
    # request — "what does AD 2011-0229 require?" wants the directive, not a
    # search within it. Requiring a query there forces the caller to invent
    # one, and a model that invents a poor one gets a poor ranking of six
    # passages it wanted all of.
    if ad_number and not (query or "").strip():
        query = "applicability required actions compliance"

    return _run(DIRECTIVES, retriever, query, SEARCH_DIRECTIVES_DESCRIPTION, k,
                aircraft_type=aircraft_type, target=target, filters=filters,
                include_superseded=include_superseded)


def search_policy(query: str, k: int = DEFAULT_RESULTS,
                  retriever=None) -> ToolResult:
    """Search the maintenance policy manual. Never returns a directive."""
    return _run(POLICY, retriever, query, SEARCH_POLICY_DESCRIPTION, k)
