from typing import List, TypedDict

from langgraph.graph import StateGraph


class AgentState(TypedDict):
    """State shared by all nodes in the sequential graph."""

    name: str
    age: int
    skills: List[str]
    final: str


def first_node(state: AgentState) -> AgentState:
    """Start building the final response."""

    state["final"] = f"Hey {state['name']}, Welcome!"
    return state


def second_node(state: AgentState) -> AgentState:
    """Append age information to the existing response."""

    state["final"] += f" Your age is {state['age']} years old."
    return state


def third_node(state: AgentState) -> AgentState:
    """Append skills after the first two nodes have already run."""

    state["final"] += f" Your skills are {state['skills']}"
    return state


graph = StateGraph(AgentState)
graph.add_node("first", first_node)
graph.add_node("second", second_node)
graph.add_node("third", third_node)

# The edges force the nodes to run in a fixed sequence.
graph.set_entry_point("first")
graph.add_edge("first", "second")
graph.add_edge("second", "third")
graph.set_finish_point("third")

agent = graph.compile()

result = agent.invoke(
    {
        "name": "Hadeed",
        "age": 22,
        "skills": ["Python", "OpenAI SDK", "LangGraph"],
    }
)
print(result["final"])
