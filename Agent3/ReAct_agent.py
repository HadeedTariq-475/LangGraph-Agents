import os
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")


# @tool exposes normal Python functions to the LLM as callable tools.
@tool
def add(x: int, y: int):
    """This function adds two numbers."""

    return x + y


@tool
def sub(x: int, y: int):
    """This function subtracts two numbers."""

    return x - y


@tool
def mul(x: int, y: int):
    """This function multiplies two numbers."""

    return x * y


@tool
def div(x: int, y: int):
    """This function divides two numbers."""

    return x / y


tools = [add, sub, mul, div]

# bind_tools tells the model which tool schemas it can request while reasoning.
llm = ChatGoogleGenerativeAI(
    model="gemma-4-26b-a4b-it",
    api_key=api_key,
    request_timeout=30,
    retries=2,
).bind_tools(tools)


class AgentState(TypedDict):
    """Messages are accumulated by LangGraph's add_messages reducer."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


def model_node(state: AgentState) -> AgentState:
    """Ask the model what to do next.

    The model can either answer directly or return tool_calls for ToolNode.
    """

    system_prompt = SystemMessage(
        content="You are my AI agent, perform the given task using the available tools."
    )
    response = llm.invoke([system_prompt] + state["messages"])
    return {"messages": response}


def should_continue(state: AgentState) -> str:
    """Route to the tools node only when the model requested a tool call."""

    messages = state["messages"]
    last_message = messages[-1]

    if not last_message.tool_calls:
        return "end"

    return "tools"


graph = StateGraph(AgentState)
graph.add_node("model", model_node)

# ToolNode automatically executes requested tool calls and returns ToolMessages.
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

# ReAct loop: model -> tools -> model until the model stops requesting tools.
graph.add_edge(START, "model")
graph.add_conditional_edges(
    "model",
    should_continue,
    {
        "end": END,
        "tools": "tools",
    },
)
graph.add_edge("tools", "model")

agent = graph.compile()


def print_stream(stream):
    """Pretty-print every state update emitted by the streaming graph."""

    for state_update in stream:
        message = state_update["messages"][-1]

        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()


# Example prompt that forces the agent to reason, use tools, and then respond.
inputs = {
    "messages": [
        (
            "user",
            "Add 40 + 18 and then multiply the result by 4. "
            "Also tell me a joke please. and then tell me sentence of the day",
        )
    ]
}
print_stream(agent.stream(inputs, stream_mode="values"))
