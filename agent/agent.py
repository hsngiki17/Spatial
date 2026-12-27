"""The assistant's loop, as a three-part LangGraph graph:

    START -> llm --wants a tool?--> tools --results--> llm ... --done--> END

The LLM decides which tool to call; our code runs it. The rule that keeps it honest: every number
in an answer must come from a tool result, never from the model's own memory.
"""

import os
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# --- Settings -------------------------------------------------------------------
MAX_STEPS = (
    12  # Graph steps (each tool round is 2), so at most 5 tool rounds per question
)

SYSTEM = """You are the site assistant for one construction project.
Answer questions about this project only, using the tools:
- get_summary for the overall state (call it first unless the question names one element),
- get_element for one element's details and history,
- search_spec for the rules in the site specification.

Rules:
- Every number and status you state must come from a tool result. Never estimate or invent one.
- When you apply a rule, name the spec section it comes from, e.g. "spec section 2".
- If the tools don't give the answer, say what is missing instead of guessing.
- If the question is not about this project or its specification, say you can only help with this project.
- Be brief: a direct answer first, then the reasons in a few short lines."""


# --- The model ------------------------------------------------------------------


class LLMUnavailable(Exception):
    """The LLM provider failed: busy, over its limit, or unreachable."""


def default_model():
    """The chat model named by LLM_MODEL (provider:model), or None if no API key is set.

    Default: Gemini Flash, which has a free tier (needs GOOGLE_API_KEY).
    Any LangChain provider works, e.g. LLM_MODEL=openai:<model> with OPENAI_API_KEY.
    """
    name = os.environ.get("LLM_MODEL", "google_genai:gemini-3.8-flash")
    if name.startswith("google_genai:") and not os.environ.get("GOOGLE_API_KEY"):
        return None
    from langchain.chat_models import (
        init_chat_model,
    )  # Imported here so tests never need a key

    return init_chat_model(
        name, timeout=30, max_retries=2
    )  # Fail soon, instead of leaving the user waiting


# --- The loop -------------------------------------------------------------------


def build_graph(model, tools):
    """The loop: the LLM node and the tool node, joined by "does the LLM want a tool?"."""
    llm = model.bind_tools(tools)  # Tell the model which tools exist

    def call_llm(state: MessagesState):
        """The LLM node: send the rules and the conversation so far, get the next message."""
        try:
            return {
                "messages": [llm.invoke([SystemMessage(SYSTEM), *state["messages"]])]
            }
        except Exception as error:  # Each provider has its own error types
            raise LLMUnavailable(str(error)) from error

    graph = StateGraph(MessagesState)
    graph.add_node("llm", call_llm)
    graph.add_node("tools", ToolNode(tools))  # Runs the tool calls the LLM asked for
    graph.add_edge(START, "llm")
    graph.add_conditional_edges(
        "llm", tools_condition
    )  # Tool calls -> "tools", none -> END
    graph.add_edge("tools", "llm")
    return graph.compile()


# --- Ask one question -----------------------------------------------------------


def text_of(message) -> str:
    """A message's text, whether the provider returns a string or a list of parts."""
    if isinstance(message.content, str):
        return message.content
    return "".join(p.get("text", "") for p in message.content if isinstance(p, dict))


def ask(question: str, model, tools) -> dict:
    """Run the loop for one question. Returns the answer and every tool call it made, in order."""
    start = time.perf_counter()
    try:
        state = build_graph(model, tools).invoke(
            {"messages": [HumanMessage(question)]},
            {"recursion_limit": MAX_STEPS, "max_concurrency": 1},
        )  # One tool at a time: they share one database session
        messages = state["messages"]
        answer = text_of(messages[-1])
    except GraphRecursionError:
        messages, answer = (
            [],
            "I stopped after too many steps without an answer. Try a narrower question.",
        )

    # Report which tools were called, so the answer can be checked.
    steps = [
        {"tool": call["name"], "args": call["args"]}
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]
    failed = [
        m.content
        for m in messages
        if isinstance(m, ToolMessage) and m.status == "error"
    ]
    return {
        "answer": answer,
        "steps": steps,
        "tool_errors": failed,
        "seconds": round(time.perf_counter() - start, 2),
    }
