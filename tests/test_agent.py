"""Tests for the site assistant, with no real LLM: a scripted fake model plays the LLM's part.

They check everything around the model: spec search, the tools' facts against truth.json,
the loop (tool call -> result -> answer), the step limit, and the /ask endpoint.
How well a real model answers is measured separately by scripts/run_evals.py.
"""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage

import app.main as api
from agent.agent import ask, build_graph
from agent.rag import spec_index
from agent.tools import make_tools
from app.database import SessionLocal
from app.models import Project
from scripts.make_site import SCANS, make_design, make_scan, save_ply

client = TestClient(api.app)


# --- Setup: a fake LLM and a demo project ---------------------------------------


class ScriptedModel(GenericFakeChatModel):
    """A fake LLM that replies with prepared messages, in order, and accepts any tools."""

    def bind_tools(self, tools, **kwargs):
        """Real models learn about the tools here; the fake one ignores them."""
        return self


def scripted(*replies):
    """A fake LLM that gives these replies, one per call."""
    return ScriptedModel(messages=iter(replies))


def tool_call(name, **args):
    """The message an LLM sends when it wants a tool."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}]
    )


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project with the demo design and both demo scans processed."""
    project_id = client.post(
        "/projects", json={"name": "Agent site", "location": "Islamabad"}
    ).json()["id"]
    design = make_design()
    client.post(f"/projects/{project_id}/design", json={"elements": design})
    for date, plan in SCANS.items():
        path = tmp_path_factory.mktemp("scans") / f"scan_{date}.ply"
        save_ply(path, make_scan(design, plan))
        with path.open("rb") as f:
            client.post(
                f"/projects/{project_id}/scans",
                data={"captured_on": date},
                files={"file": (path.name, f)},
            )
    db = SessionLocal()
    yield db, db.get(Project, project_id)
    db.close()


def run_tool(tools, name, **args):
    """Run one tool by name and return its result."""
    return json.loads(next(t for t in tools if t.name == name).invoke(args))


# --- Retrieval ---------------------------------------------------------------


@pytest.mark.parametrize(
    "query, section",
    [
        ("What is the position tolerance for a column?", "2. Position tolerance"),
        ("When can we pour the slab?", "6. Slab pour"),
        ("How fast must a suspected crack be inspected?", "5. Cracks"),
        ("What do we need to sign off a level?", "7. Sign-off of a level"),
        (
            "C-5 is 54 mm off, can the engineer accept it?",
            "3. Remedial action for out-of-tolerance elements",
        ),
    ],
)
def test_spec_search_finds_the_right_section(query, section):
    assert spec_index().search(query)[0]["section"] == section


def test_spec_search_returns_nothing_for_unrelated_words():
    assert spec_index().search("pizza recipe") == []


# --- Tools: the facts the agent will quote ------------------------------------


def test_summary_tool_reports_the_latest_scan(project):
    summary = run_tool(make_tools(*project), "get_summary")
    assert summary["latest_scan"]["captured_on"] == "2026-12-15"
    assert summary["latest_scan"]["complete_percent"] == 92.9
    assert [e["code"] for e in summary["out_of_tolerance"]] == ["C-5"]


def test_element_tool_gives_history_and_accepts_lower_case(project):
    c5 = run_tool(make_tools(*project), "get_element", code="c-5")
    assert [h["status"] for h in c5["history"]] == ["built", "out_of_tolerance"]
    assert c5["history"][-1]["deviation_mm"] > 20


def test_element_tool_reports_unknown_codes(project):
    assert "error" in run_tool(make_tools(*project), "get_element", code="X-99")


# --- The loop ----------------------------------------------------------------


def test_loop_runs_the_tool_the_model_asks_for_and_returns_its_answer(project):
    tools = make_tools(*project)
    model = scripted(
        tool_call("get_element", code="C-5"),
        AIMessage(content="C-5 is out of tolerance (spec section 2)."),
    )
    state = build_graph(model, tools).invoke({"messages": [("user", "Is C-5 OK?")]})
    result = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert json.loads(result.content)["code"] == "C-5"  # Our code ran the tool
    assert state["messages"][-1].content.startswith("C-5 is out of tolerance")


def test_ask_lists_every_tool_call_in_order(project):
    every_element = AIMessage(
        content="",
        tool_calls=[  # Real LLMs often ask for many at once
            {"name": "get_element", "args": {"code": e["code"]}, "id": e["code"]}
            for e in make_design()
        ],
    )
    model = scripted(
        tool_call("get_summary"),
        every_element,
        tool_call("search_spec", query="slab pour"),
        AIMessage(content="Not yet: C-5 is out of tolerance."),
    )
    result = ask("Can we pour the slab?", model, make_tools(*project))
    assert [s["tool"] for s in result["steps"]] == [
        "get_summary",
        *["get_element"] * 14,
        "search_spec",
    ]
    assert result["answer"] == "Not yet: C-5 is out of tolerance."
    assert result["tool_errors"] == []


def test_ask_stops_a_model_that_never_finishes(project):
    endless = scripted(*[tool_call("get_summary") for _ in range(20)])
    result = ask("Loop forever", endless, make_tools(*project))
    assert "too many steps" in result["answer"]


# --- The endpoint ------------------------------------------------------------


def test_ask_endpoint_without_an_llm_is_503(project, monkeypatch):
    monkeypatch.setattr(api, "llm", None)
    response = client.post(
        f"/projects/{project[1].id}/ask", json={"question": "How far along are we?"}
    )
    assert response.status_code == 503


def test_ask_endpoint_answers_with_its_steps(project, monkeypatch):
    monkeypatch.setattr(
        api,
        "llm",
        scripted(tool_call("get_summary"), AIMessage(content="92.9% complete.")),
    )
    response = client.post(
        f"/projects/{project[1].id}/ask", json={"question": "How far along are we?"}
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "92.9% complete."
    assert response.json()["steps"] == [{"tool": "get_summary", "args": {}}]


def test_ask_endpoint_is_503_when_the_llm_fails(project, monkeypatch):
    class BusyModel(ScriptedModel):  # A provider over its limit
        def _generate(self, *args, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(api, "llm", BusyModel(messages=iter([])))
    response = client.post(
        f"/projects/{project[1].id}/ask", json={"question": "How far along are we?"}
    )
    assert response.status_code == 503
    assert "try again" in response.json()["detail"]
