"""The agent: its tools as a model can call them, and the loop over them."""

from advisor.agent.budget import (
    Budget,
    ContextBudgetError,
    estimate_tokens,
    measure,
)
from advisor.agent.trace import (
    DEFAULT_TRACE_DIR,
    SCHEMA_VERSION,
    ModelCall,
    Trace,
    from_answer,
    read_all,
    read_trace,
    write_trace,
)
from advisor.agent.prompt import (
    GEMINI_SYSTEM_PROMPT,
    LOCAL_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    prompt_for,
    build_system_prompt,
)
from advisor.agent.loop import (
    DEFAULT_MAX_STEPS,
    Agent,
    AgentAnswer,
    ToolCallRecord,
    build_agent,
)
from advisor.agent.bindings import (
    COMPUTE_COMPLIANCE_DESCRIPTION,
    GET_AIRCRAFT_DESCRIPTION,
    ComputeComplianceArgs,
    GetAircraftArgs,
    SearchDirectivesArgs,
    SearchPolicyArgs,
    build_tools,
    read_tool_output,
    tool_specs,
)

__all__ = [
    "COMPUTE_COMPLIANCE_DESCRIPTION",
    "DEFAULT_TRACE_DIR",
    "SCHEMA_VERSION",
    "GEMINI_SYSTEM_PROMPT",
    "LOCAL_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "prompt_for",
    "DEFAULT_MAX_STEPS",
    "Agent",
    "AgentAnswer",
    "Budget",
    "ContextBudgetError",
    "GET_AIRCRAFT_DESCRIPTION",
    "ComputeComplianceArgs",
    "GetAircraftArgs",
    "SearchDirectivesArgs",
    "SearchPolicyArgs",
    "ModelCall",
    "ToolCallRecord",
    "Trace",
    "build_agent",
    "from_answer",
    "read_all",
    "read_trace",
    "write_trace",
    "build_system_prompt",
    "build_tools",
    "estimate_tokens",
    "measure",
    "read_tool_output",
    "tool_specs",
]
