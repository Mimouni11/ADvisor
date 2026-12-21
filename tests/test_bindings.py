"""The tools as a model calls them.

The schemas matter as much as the behaviour: a model fills them from a
description and cannot ask what a field means.
"""

from __future__ import annotations

import json

import pytest

from advisor.agent import build_tools, read_tool_output, tool_specs
from advisor.agent.bindings import (
    COMPUTE_COMPLIANCE_DESCRIPTION,
    SearchDirectivesArgs,
    GET_AIRCRAFT_DESCRIPTION,
    ComputeComplianceArgs,
    _compute,
)
from advisor.tools import SEARCH_DIRECTIVES_DESCRIPTION, SEARCH_POLICY_DESCRIPTION


def _flat(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------
# All four tools, described
# --------------------------------------------------------------------------

def test_all_four_tools_are_bound():
    assert {t.name for t in build_tools()} == {
        "search_directives", "search_policy", "get_aircraft",
        "compute_compliance"}


@pytest.mark.parametrize("description", [
    SEARCH_DIRECTIVES_DESCRIPTION, SEARCH_POLICY_DESCRIPTION,
    GET_AIRCRAFT_DESCRIPTION, COMPUTE_COMPLIANCE_DESCRIPTION])
def test_every_description_says_when_not_to_use_the_tool(description):
    """T-35. The model routes on these alone, and choosing the wrong tool is
    the failure that matters — not using a tool badly."""
    assert "Do NOT use for" in _flat(description)


def test_the_descriptions_point_at_each_other():
    """Four tools that each answer part of one question. A description that
    does not name the others leaves the model to guess the sequence."""
    assert "search_directives" in _flat(GET_AIRCRAFT_DESCRIPTION)
    assert "compute_compliance" in _flat(GET_AIRCRAFT_DESCRIPTION)
    assert "get_aircraft" in _flat(COMPUTE_COMPLIANCE_DESCRIPTION)


def test_the_compliance_description_forbids_inventing_a_date():
    """The one rule that keeps a fluent wrong deadline out of an answer."""
    flat = _flat(COMPUTE_COMPLIANCE_DESCRIPTION)
    assert "Never state a due date that did not come from this tool" in flat


def test_the_compliance_description_warns_against_copying_counters():
    assert "do not copy those numbers" in _flat(COMPUTE_COMPLIANCE_DESCRIPTION)


def test_every_tool_has_a_schema_and_a_description():
    for spec in tool_specs():
        assert spec["description"].strip()
        assert spec["args"].model_json_schema()["properties"]


# --------------------------------------------------------------------------
# Schemas a model can fill
# --------------------------------------------------------------------------

def test_enumerated_fields_constrain_what_a_model_can_pass():
    """A free-text aircraft_type would let a model invent "A319" and get an
    empty result that reads as "no AD applies"."""
    schema = tool_specs()[0]["args"].model_json_schema()
    rendered = json.dumps(schema)
    assert "ATR 72" in rendered and "A320" in rendered


def test_whichever_is_constrained_to_the_two_real_options():
    schema = json.dumps(ComputeComplianceArgs.model_json_schema())
    assert "first" in schema and "later" in schema


def test_the_compliance_schema_does_not_ask_for_counters():
    """The binding reads them from the registry. Asking a model to relay hours,
    cycles and two utilisation rates invites a mistyped digit in exactly the
    numbers the due date is computed from."""
    fields = set(ComputeComplianceArgs.model_fields)
    for leaked in ("current_flight_hours", "current_cycles", "as_of",
                   "avg_fh_per_month", "avg_cycles_per_month"):
        assert leaked not in fields


def test_result_counts_are_bounded():
    schema = tool_specs()[0]["args"].model_json_schema()["properties"]["k"]
    assert schema["minimum"] == 1 and schema["maximum"] == 20


# --------------------------------------------------------------------------
# compute_compliance through the binding
# --------------------------------------------------------------------------

def test_it_reads_the_counters_itself():
    """Only a tail number and the AD's own intervals come from the model."""
    result = _compute("2011-0229", "ts-imh", cycles_interval=24_000,
                      count_from="first_flight")
    assert result.ok
    assert result.data["overdue"] is True
    assert result.data["limits"][0]["remaining"] == -960


def test_a_tail_number_is_tidied_before_lookup():
    assert _compute("2011-0229", "  TS-IMH ", cycles_interval=24_000,
                    count_from="first_flight").ok


def test_no_interval_is_refused_with_what_to_do_about_it():
    """A model that skipped reading the AD must be told to go and read it."""
    failed = _compute("2020-0227R1", "TS-IMC")
    assert failed.error == "no_interval"
    assert "search_directives" in failed.message


def test_an_unknown_tail_comes_back_as_the_tail_error():
    failed = _compute("2011-0229", "TS-IMZ", cycles_interval=24_000)
    assert failed.error == "unknown_tail_number"


def test_no_recorded_action_says_how_to_count_from_first_flight():
    """The commonest reason an interval has no origin, and the fix is an
    argument the model can set."""
    failed = _compute("2099-0001", "TS-IMA", months_interval=12)
    assert failed.error == "no_reference_point"
    assert "first_flight" in failed.message


def test_whichever_later_reaches_the_calculation():
    first = _compute("2020-0227R1", "TS-IMC", flight_hours_interval=5000,
                     months_interval=24, whichever="first")
    later = _compute("2020-0227R1", "TS-IMC", flight_hours_interval=5000,
                     months_interval=24, whichever="later")
    assert first.data["internal_due_date"] != later.data["internal_due_date"]
    assert later.data["whichever"] == "later"


def test_the_working_travels_with_the_answer():
    """A planner has to be able to check the arithmetic."""
    result = _compute("2011-0229", "TS-IMH", cycles_interval=24_000,
                      count_from="first_flight")
    assert any("Driving limit" in line for line in result.notes)
    assert any("§" in line for line in result.notes)


def test_a_projected_date_is_flagged_through_the_binding():
    result = _compute("2020-0227R1", "TS-IMC", flight_hours_interval=5000,
                      whichever="first")
    assert result.data["date_is_projected"] is True


# --------------------------------------------------------------------------
# Nothing may break the loop
# --------------------------------------------------------------------------

def test_every_tool_returns_a_json_string():
    """What crosses to the model is text. Success and failure share a type so
    the loop never branches on the return type before reading the answer."""
    tools = {t.name: t for t in build_tools()}
    raw = tools["get_aircraft"].invoke({"tail_number": "TS-IMA"})
    assert isinstance(raw, str)
    assert json.loads(raw)["ok"] is True


def test_an_unexpected_failure_is_returned_not_raised():
    """A tool that raises kills the run. Even a bug arrives as a value."""
    tools = {t.name: t for t in build_tools()}
    out = read_tool_output(tools["compute_compliance"].invoke(
        {"ad_number": "x", "tail_number": "TS-IMA", "months_interval": -1}))
    assert out["ok"] is False
    assert out["error"]


def test_a_wrongly_typed_argument_does_not_raise():
    """Pydantic rejects this at the tool boundary, before the wrapper runs —
    so it is handled by the StructuredTool itself. A model that emits the
    wrong type must get a correction, not end the run."""
    tools = {t.name: t for t in build_tools()}
    out = read_tool_output(tools["get_aircraft"].invoke({"tail_number": None}))
    assert out["ok"] is False
    assert out["error"] == "invalid_arguments"
    assert "schema" in out["message"]


def test_a_missing_required_argument_does_not_raise():
    """compute_compliance, not search_directives: the latter has no required
    argument any more, because naming a directive and asking for nothing in
    particular is a real request."""
    tools = {t.name: t for t in build_tools()}
    out = read_tool_output(tools["compute_compliance"].invoke({}))
    assert out["ok"] is False
    assert out["error"] == "invalid_arguments"


def test_search_directives_has_no_required_argument():
    """A model called it with ad_number alone and was rejected by the schema
    before the tool ran."""
    assert not SearchDirectivesArgs.model_json_schema().get("required")


def test_a_failure_is_shaped_like_a_success():
    """The loop should not need to know which tool failed to read the answer."""
    tools = {t.name: t for t in build_tools()}
    bad = read_tool_output(tools["get_aircraft"].invoke({"tail_number": "TS-IMZ"}))
    good = read_tool_output(tools["get_aircraft"].invoke({"tail_number": "TS-IMA"}))
    assert set(bad) <= set(good) | {"error", "message"}
    assert bad["tool"] == good["tool"]
