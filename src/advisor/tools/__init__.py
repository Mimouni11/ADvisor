"""The agent's tools. Each returns its errors rather than raising them.

An agent cannot catch an exception — it sees whatever a tool returns. So every
failure here is a value, and a tool that found nothing is distinguishable from
one that was asked wrongly: only the first means "no requirement exists".
"""

from advisor.tools.compliance import (
    Compliance,
    ComplianceError,
    Limit,
    LimitOutcome,
    Reference,
    buffer_for,
    compute_compliance,
)
from advisor.tools.fleet import get_aircraft, list_tail_numbers, load_fleet
from advisor.tools.results import ToolResult, jsonable
from advisor.tools.search import (
    SEARCH_DIRECTIVES_DESCRIPTION,
    SEARCH_POLICY_DESCRIPTION,
    reset_shared_retriever,
    search_directives,
    search_policy,
    shared_retriever,
)

__all__ = [
    "SEARCH_DIRECTIVES_DESCRIPTION",
    "SEARCH_POLICY_DESCRIPTION",
    "Compliance",
    "ComplianceError",
    "Limit",
    "LimitOutcome",
    "Reference",
    "ToolResult",
    "buffer_for",
    "compute_compliance",
    "get_aircraft",
    "jsonable",
    "list_tail_numbers",
    "load_fleet",
    "reset_shared_retriever",
    "search_directives",
    "search_policy",
    "shared_retriever",
]
