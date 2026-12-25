

# --------------------------------------------------------------------------
# A dropped call is not a wrong answer
# --------------------------------------------------------------------------

def test_a_broken_call_routes_to_repair_not_to_the_end():
    """nemotron-3-nano ended two queries with "<tool_call>\\n<function=
    search_directives>" and the loop accepted it as the final answer."""
    from langchain_core.messages import AIMessage

    from advisor.agent.loop import Agent

    agent = Agent.__new__(Agent)
    agent.max_steps = 6
    state = {"messages": [AIMessage(content="<tool_call>\n<function=search_directives>")],
             "steps": 1, "repairs": 0, "protocol_notes": []}
    assert agent._next(state) == "repair"


def test_a_real_answer_still_ends_the_run():
    from langchain_core.messages import AIMessage

    from advisor.agent.loop import Agent
    from langgraph.graph import END

    agent = Agent.__new__(Agent)
    agent.max_steps = 6
    state = {"messages": [AIMessage(content="AD 2011-0229 applies to TS-IMC.")],
             "steps": 1, "repairs": 0, "protocol_notes": []}
    assert agent._next(state) == END


def test_a_rescued_call_is_run_rather_than_asked_for_again():
    """The model already chose the tool and the arguments. Asking again spends a
    model call to get back what is in front of us."""
    from langchain_core.messages import AIMessage

    from advisor.agent.loop import Agent

    agent = Agent.__new__(Agent)
    agent.max_steps = 6
    agent._by_name = {"search_directives": object()}
    agent.on_event = lambda *a, **k: None
    state = {"messages": [AIMessage(
        content='<function=search_directives>{"ad_number": "2014-0144R1"}'
                '</function>')],
        "steps": 1, "repairs": 0, "protocol_notes": []}

    out = agent._repair(state)
    produced = out["messages"][0]
    assert [c["name"] for c in produced.tool_calls] == ["search_directives"]
    assert agent._after_repair({"messages": [produced], "repairs": 0}) == "tools"


def test_a_truncated_call_is_asked_for_again_and_then_given_up_on():
    from langchain_core.messages import AIMessage

    from advisor.agent.loop import Agent
    from langgraph.graph import END

    agent = Agent.__new__(Agent)
    agent.max_steps = 6
    agent._by_name = {"search_directives": object()}
    agent.on_event = lambda *a, **k: None
    broken = AIMessage(content="<tool_call>\n<function=search_directives>")

    state = {"messages": [broken], "steps": 1, "repairs": 0,
             "protocol_notes": []}
    first = agent._repair(state)
    assert first["repairs"] == 1
    assert agent._after_repair({**first, "messages": first["messages"]}) == "model"

    spent = agent._repair({"messages": [broken], "steps": 1,
                           "repairs": agent.MAX_REPAIRS,
                           "protocol_notes": []})
    assert spent["repairs"] == agent.MAX_REPAIRS + 1
    assert agent._after_repair({**spent, "messages": spent["messages"]}) == END
