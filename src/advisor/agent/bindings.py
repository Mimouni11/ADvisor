"""The four tools, as a model can call them.

Two things separate this layer from the tools themselves.

**A model cannot construct a dataclass.** ``compute_compliance`` takes ``Limit``
and ``Reference`` objects; what arrives from a model is flat JSON. The
conversion lives here so the tool keeps a typed interface and the model gets a
flat one.

**A model should not relay numbers it could mistype.** The obvious binding for
``compute_compliance`` would take the aircraft's hours, cycles, as-of date and
two utilisation rates as arguments, copied by the model out of an earlier
``get_aircraft`` result. Those five numbers are exactly what the due date is
computed from, so a single transcribed digit produces a confident wrong
deadline that nothing downstream can catch. The binding takes a tail number and
reads the counters itself.

Descriptions say when **not** to use each tool. The model routes on them alone,
and the failure that matters is picking the wrong tool, not using a tool badly.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from advisor.tools import (
    SEARCH_DIRECTIVES_DESCRIPTION,
    SEARCH_POLICY_DESCRIPTION,
    ToolResult,
    get_aircraft,
    search_directives,
    search_policy,
)
from advisor.tools.compliance import (
    ComplianceError,
    Limit,
    Reference,
    compute_compliance,
)

GET_AIRCRAFT_DESCRIPTION = """\
Look up one aircraft in the fleet registry by its tail number, for example
TS-IMA.

Returns its model and serial number, current flight hours and cycles with the
date they were read, the modifications and Service Bulletins embodied, and its
recorded AD compliance history.

Use for: anything about a specific aircraft, and always before deciding whether
a directive applies to it — applicability turns on the serial number and on
which modifications are embodied, neither of which can be guessed.

Do NOT use for: what a directive requires, which is search_directives, or for
computing when work is due, which is compute_compliance. Do not invent a tail
number; if the one given is not in the registry this tool returns the ones that
are.
"""

COMPUTE_COMPLIANCE_DESCRIPTION = """\
Work out when an AD task is due for one aircraft: the compliance limit, the
internal due point after the organisation's planning buffer, and whether it is
already late.

Give it the tail number and the intervals the AD states. It reads the
aircraft's counters and its compliance history from the registry itself, so do
not copy those numbers from an earlier result — a mistyped digit here becomes a
wrong deadline.

Pass whichever="later" when the AD says "whichever occurs later". The default is
"first". Read the AD's own wording and do not assume.

Use for: every question about a date, a deadline, remaining hours or cycles, or
whether something is overdue.

Do NOT use for: deciding whether the AD applies at all — that is the
applicability text from search_directives read against get_aircraft. Never state
a due date that did not come from this tool.
"""


# --------------------------------------------------------------------------
# Argument schemas
# --------------------------------------------------------------------------

class SearchDirectivesArgs(BaseModel):
    query: str = Field(
        default="",
        description="What to look for. May be left out when ad_number is set "
                    "and you want the whole directive.")
    aircraft_type: Literal["ATR 72", "A320"] | None = Field(
        default=None, description="Narrow to one type family.")
    target: Literal["aircraft", "engine", "propeller", "appliance"] | None = Field(
        default=None, description="Narrow to what the directive is about.")
    ad_number: str | None = Field(
        default=None,
        description="Restrict the search to one directive, e.g. 2011-0229 or "
                    "2020-0227R1. Set this whenever the question names an AD: "
                    "searching for the number as free text returns only that "
                    "AD's header, never its applicability or required actions.")
    include_superseded: bool = Field(
        default=False,
        description="Include directives that have been replaced. They impose "
                    "no current requirement and arrive labelled.")
    k: int = Field(default=5, ge=1, le=20, description="How many passages.")


class SearchPolicyArgs(BaseModel):
    query: str = Field(description="What to look for in the policy manual.")
    k: int = Field(default=5, ge=1, le=20, description="How many clauses.")


class GetAircraftArgs(BaseModel):
    tail_number: str = Field(description="For example TS-IMA.")


class ComputeComplianceArgs(BaseModel):
    ad_number: str = Field(description="For example 2020-0227R1.")
    tail_number: str = Field(description="For example TS-IMC.")
    flight_hours_interval: float | None = Field(
        default=None, description="Flight-hour interval the AD states.")
    cycles_interval: float | None = Field(
        default=None, description="Flight-cycle interval the AD states.")
    months_interval: float | None = Field(
        default=None, description="Calendar interval in months.")
    whichever: Literal["first", "later"] = Field(
        default="first",
        description='Use "later" only when the AD says "whichever occurs later".')
    count_from: Literal["last_action", "first_flight"] = Field(
        default="last_action",
        description='Where the interval starts. Use "first_flight" when the AD '
                    'says "since the aeroplane first flight".')


# --------------------------------------------------------------------------
# Callables
# --------------------------------------------------------------------------

TOOL = "compute_compliance"


def _compute(ad_number: str, tail_number: str,
             flight_hours_interval: float | None = None,
             cycles_interval: float | None = None,
             months_interval: float | None = None,
             whichever: str = "first",
             count_from: str = "last_action") -> ToolResult:
    """Flat arguments in, a computed answer out, counters read from the fleet."""
    limits = [
        limit for limit in (
            Limit("flight_hours", flight_hours_interval, "FH")
            if flight_hours_interval else None,
            Limit("cycles", cycles_interval, "FC") if cycles_interval else None,
            Limit("calendar", months_interval, "months")
            if months_interval else None,
        ) if limit is not None
    ]
    if not limits:
        return ToolResult.failed(
            TOOL, "no_interval",
            f"No interval was given for AD {ad_number}. Read its Required "
            f"Action section with search_directives and pass the flight hours, "
            f"cycles or months it states.")

    found = get_aircraft(tail_number)
    if not found.ok:
        return ToolResult.failed(TOOL, found.error, found.message)

    aircraft = found.data
    counters = aircraft.get("counters", {}) or {}

    if count_from == "first_flight":
        reference = Reference(
            date=date.fromisoformat(aircraft["date_of_manufacture"]),
            flight_hours=0.0, cycles=0, source="aeroplane first flight")
    else:
        record = _last_action(aircraft, ad_number)
        if record is None:
            return ToolResult.failed(
                TOOL, "no_reference_point",
                f"{aircraft['tail_number']} has no recorded action for AD "
                f"{ad_number}, so an interval counted from the last action has "
                f"no origin. If the AD counts from the aeroplane's first "
                f"flight, pass count_from=\"first_flight\".")
        reference = Reference(
            date=date.fromisoformat(record["action_date"]),
            flight_hours=record.get("at_flight_hours"),
            cycles=record.get("at_cycles"),
            source=f"last recorded action for AD {ad_number}")

    try:
        result = compute_compliance(
            ad_number, limits, reference,
            current_flight_hours=counters.get("flight_hours"),
            current_cycles=counters.get("cycles"),
            as_of=date.fromisoformat(aircraft["as_of"]) if aircraft.get("as_of")
            else None,
            avg_flight_hours_per_month=counters.get("avg_fh_per_month"),
            avg_cycles_per_month=counters.get("avg_cycles_per_month"),
            whichever=whichever)
    except ComplianceError as error:
        return ToolResult.failed(TOOL, "invalid_request", str(error))

    answer = ToolResult(tool=TOOL, data=_present(result, aircraft))
    answer.notes = [line for line in result.explain()]
    return answer


def _last_action(aircraft: dict, ad_number: str) -> dict | None:
    matching = [r for r in aircraft.get("compliance_records", [])
                if str(r.get("ad_reference", "")).upper() == ad_number.upper()]
    return max(matching, key=lambda r: r["action_date"]) if matching else None


def _present(result, aircraft: dict) -> dict[str, Any]:
    return {
        "ad_number": result.ad_number,
        "tail_number": aircraft.get("tail_number"),
        "status": result.status,
        "overdue": result.overdue,
        "past_internal_due_point": result.past_due_point,
        "driving_limit": result.driving or None,
        "compliance_limit_date": result.limit_date,
        "internal_due_date": result.due_date,
        "date_is_projected": result.projected,
        "emergency_ad": result.emergency,
        "whichever": result.whichever,
        "reference_point": {
            "date": result.reference.date,
            "source": result.reference.source,
        },
        "limits": [
            {
                "kind": o.kind,
                "interval": o.interval,
                "unit": o.unit,
                "buffer": o.buffer,
                "buffer_reason": o.buffer_reason,
                "remaining": o.remaining,
                "limit_value": o.limit_value,
                "due_point_value": o.due_point_value,
                "limit_date": o.limit_date,
                "due_date": o.due_date,
                "projected": o.projected,
                "exceeded": o.exceeded,
                "note": o.note or None,
            } for o in result.limits
        ],
        "unresolved": result.unresolved,
    }


SPECS: list[dict[str, Any]] = [
    {"name": "search_directives", "func": search_directives,
     "args": SearchDirectivesArgs, "description": SEARCH_DIRECTIVES_DESCRIPTION},
    {"name": "search_policy", "func": search_policy,
     "args": SearchPolicyArgs, "description": SEARCH_POLICY_DESCRIPTION},
    {"name": "get_aircraft", "func": get_aircraft,
     "args": GetAircraftArgs, "description": GET_AIRCRAFT_DESCRIPTION},
    {"name": "compute_compliance", "func": _compute,
     "args": ComputeComplianceArgs, "description": COMPUTE_COMPLIANCE_DESCRIPTION},
]


def tool_specs() -> list[dict[str, Any]]:
    """The four tools, provider-independent."""
    return [dict(spec) for spec in SPECS]


def build_tools() -> list:
    """LangChain StructuredTools, each returning a JSON string.

    **Every outcome is a JSON string, including every failure.** Success and
    failure have the same type because what crosses to the model is text
    either way, and a loop that must branch on the return type before it can
    read the answer is a loop with a second failure mode.

    Three things can go wrong and none of them may raise:

    * the tool reports a problem — an unknown tail, a missing interval;
    * the tool has a bug;
    * the model emits an argument of the wrong type, which Pydantic rejects
      at this boundary **before** the tool is called at all. That one is easy
      to miss: the wrapper below never runs, so it is handled by the
      StructuredTool itself.
    """
    import json  # noqa: PLC0415

    from langchain_core.tools import StructuredTool  # noqa: PLC0415

    def encode(result: ToolResult) -> str:
        return json.dumps(result.as_dict(), ensure_ascii=False)

    def wrap(name, func):
        def call(**kwargs):
            try:
                result = func(**kwargs)
            except Exception as error:                  # noqa: BLE001
                return encode(ToolResult.failed(
                    name, "unexpected_error",
                    f"{type(error).__name__}: {error}"))
            return encode(result) if isinstance(result, ToolResult) \
                else json.dumps(result, ensure_ascii=False, default=str)
        return call

    def on_invalid_arguments(name):
        def handler(error) -> str:
            return encode(ToolResult.failed(
                name, "invalid_arguments",
                f"The arguments given to {name} were rejected: {error}. "
                f"Check the tool's schema and call it again."))
        return handler

    return [
        StructuredTool.from_function(
            func=wrap(spec["name"], spec["func"]),
            name=spec["name"],
            description=spec["description"].strip(),
            args_schema=spec["args"],
            handle_validation_error=on_invalid_arguments(spec["name"]),
        )
        for spec in SPECS
    ]


def read_tool_output(raw) -> dict:
    """A tool's output as a dict, whatever shape it arrived in."""
    import json  # noqa: PLC0415

    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {"ok": True, "data": raw}
