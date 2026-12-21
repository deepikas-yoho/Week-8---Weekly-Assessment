import json

import pytest

from app import agent, config, db, tools
from app import llm as llm_mod

CTX = tools.ExecContext(run_id="t1", user_id="u")


# ---------------------------------------------------------------- tools
def test_query_sales_march():
    assert tools.execute_tool("query_sales", {"month": "March"}, CTX) == "482000"


def test_query_sales_sql_injection_is_just_an_invalid_month():
    with pytest.raises(tools.ToolError):
        tools.execute_tool("query_sales", {"month": "March' OR '1'='1"}, CTX)


@pytest.mark.parametrize("expr,expected", [("482000*0.12", "57840"), ("(2+3)*4", "20"), ("10/4", "2.5"), ("-5+2", "-3")])
def test_calculate_ok(expr, expected):
    assert tools.execute_tool("calculate", {"expression": expr}, CTX) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "2**9999", "1/0", "abs(-1)", "a+1"])
def test_calculate_rejects_unsafe(expr):
    with pytest.raises(tools.ToolError):
        tools.execute_tool("calculate", {"expression": expr}, CTX)


def test_schema_validation():
    with pytest.raises(tools.ToolError):
        tools.execute_tool("query_sales", {}, CTX)                       # missing
    with pytest.raises(tools.ToolError):
        tools.execute_tool("query_sales", {"month": 3}, CTX)             # wrong type
    with pytest.raises(tools.ToolError):
        tools.execute_tool("query_sales", {"month": "March", "x": 1}, CTX)  # extra arg
    with pytest.raises(tools.ToolError):
        tools.execute_tool("nope", {}, CTX)                              # unknown tool


# ---------------------------------------------------------------- agent loop
def test_expected_output_march_sales():
    run_id = agent.start_run("What were March sales and what is 12% of that?", "alice")
    run = agent.get_run(run_id)
    assert run["status"] == "completed"
    steps = [s for s in run["steps"] if s["action"] != "Final Answer"]
    assert steps[0]["action"] == "query_sales" and steps[0]["observation"] == "482000"
    assert steps[1]["action"] == "calculate" and steps[1]["observation"] == "57840"
    assert "57840" in run["final_answer"]


def test_state_dictionary_has_required_keys():
    run_id = agent.start_run("What were April sales?", "alice")
    state = agent.load_state(run_id)
    for key in ("goal", "messages", "steps", "tokens_used", "status"):
        assert key in state
    assert state["tokens_used"] > 0


def test_invalid_json_arguments_are_handled_safely():
    llm_mod.set_llm(llm_mod.ScriptedLLM([
        "Thought: try\nAction: query_sales\nAction Input: {month: March",
        'Thought: fixed\nAction: query_sales\nAction Input: {"month": "March"}',
        "Thought: done\nFinal Answer: March sales were 482000.",
    ]))
    run = agent.get_run(agent.start_run("March sales please", "bob"))
    assert run["status"] == "completed"
    assert run["steps"][0]["status"] == "invalid_json"
    assert "valid JSON" in run["steps"][0]["observation"]


def test_tool_errors_are_observations_and_retries_are_limited():
    llm_mod.set_llm(llm_mod.ScriptedLLM(
        ['Thought: x\nAction: query_sales\nAction Input: {"month": "Smarch"}']))   # fails forever
    run = agent.get_run(agent.start_run("sales for Smarch", "carol"))
    statuses = [s["status"] for s in run["steps"]]
    assert statuses.count("error") == config.MAX_TOOL_RETRIES + 1      # first try + 2 retries
    assert "tool_disabled" in statuses                                 # then the tool is switched off
    assert run["steps"][0]["observation"].startswith("ERROR")


def test_max_iterations_stops_runaway_loop():
    run = agent.get_run(agent.start_run("runaway loop forever on sales", "dave"))
    assert run["status"] == "stopped_max_iterations"
    assert max(s["step"] for s in run["steps"]) == config.MAX_ITERATIONS
    assert "15" in run["final_answer"]


def test_token_budget_stops_run(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOKENS_PER_RUN", 1500)
    run = agent.get_run(agent.start_run("runaway loop forever on sales", "erin"))
    assert run["status"] == "stopped_token_budget"


def test_sliding_window():
    msgs = [{"role": "user", "content": str(i)} for i in range(40)]
    trimmed = agent.trim_window(msgs)
    assert len(trimmed) == config.WINDOW_SIZE
    assert trimmed[0]["content"] == "0" and trimmed[-1]["content"] == "39"


def test_long_term_memory_is_stored_and_used_by_second_run():
    agent.start_run("What were March sales and what is 12% of that?", "frank")
    assert db.query("SELECT fact FROM memories WHERE user_id='frank'")
    run_id = agent.start_run("What were March sales and what is 15% of that?", "frank")
    run = agent.get_run(run_id)
    assert agent.load_state(run_id)["memories"]                      # retrieved
    assert run["steps"][0]["action"] == "calculate"                  # no query_sales needed
    assert "72300" in run["final_answer"]                            # 482000 * 0.15
    # another user must not see frank's memory
    other = agent.load_state(agent.start_run("What were March sales?", "gina"))
    assert other["memories"] == []


def test_parse_react_formats():
    p = agent.parse_react('Thought: a\nAction: calculate\nAction Input: {"expression": "1+1"}\nObservation: fake')
    assert p["kind"] == "action" and json.loads(p["raw"]) == {"expression": "1+1"}
    assert agent.parse_react("Thought: a\nFinal Answer: 42")["answer"] == "42"
    assert agent.parse_react("blah")["kind"] == "invalid"
