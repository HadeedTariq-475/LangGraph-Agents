from typing import TypedDict

from langgraph.graph import StateGraph


class AgentState(TypedDict):
    """The simplest possible LangGraph state."""

    message: str


def greeting_node(state: AgentState) -> AgentState:
    """Update the message field and return the new state."""

    state["message"] = (
        "Hey " + state["message"] + " You are doing a great job learning LangGraph."
    )
    return state


# Create a graph that accepts AgentState dictionaries.
graph = StateGraph(AgentState)

# Register one node and make it both the entry and finish point.
graph.add_node("greeter", greeting_node)
graph.set_entry_point("greeter")
graph.set_finish_point("greeter")

# Compile the graph before invoking it.
app = graph.compile()

result = app.invoke({"message": "Hadeed"})
print(result["message"])
