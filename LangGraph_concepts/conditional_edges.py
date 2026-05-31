from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    """State for two independent routing decisions."""

    num1: int
    num2: int
    opt1: str
    num3: int
    num4: int
    opt2: str
    final1: int
    final2: int


def adder(state: AgentState) -> AgentState:
    """Add num1 and num2, then store the result in final1."""

    state["final1"] = state["num1"] + state["num2"]
    return state


def subtractor(state: AgentState) -> AgentState:
    """Subtract num2 from num1, then store the result in final1."""

    state["final1"] = state["num1"] - state["num2"]
    return state


def multiplier(state: AgentState) -> AgentState:
    """Multiply num3 and num4, then store the result in final2."""

    state["final2"] = state["num3"] * state["num4"]
    return state


def divider(state: AgentState) -> AgentState:
    """Integer-divide num3 by num4, then store the result in final2."""

    state["final2"] = state["num3"] // state["num4"]
    return state


def decide_next_node1(state: AgentState) -> str:
    """Choose the first math node using opt1."""

    if state["opt1"] == "+":
        return "addition_operation"

    return "subtraction_operation"


def decide_next_node2(state: AgentState) -> str:
    """Choose the second math node using opt2."""

    if state["opt2"] == "*":
        return "multiply_operation"

    return "division_operation"


graph = StateGraph(AgentState)

# Router nodes simply pass state through; conditional edges do the routing.
graph.add_node("adder", adder)
graph.add_node("subtract", subtractor)
graph.add_node("multiply", multiplier)
graph.add_node("divider", divider)
graph.add_node("router1", lambda state: state)
graph.add_node("router2", lambda state: state)

graph.add_edge(START, "router1")
graph.add_conditional_edges(
    "router1",
    decide_next_node1,
    {
        "addition_operation": "adder",
        "subtraction_operation": "subtract",
    },
)

# After the first operation, route to the second operation.
graph.add_edge("adder", "router2")
graph.add_edge("subtract", "router2")
graph.add_conditional_edges(
    "router2",
    decide_next_node2,
    {
        "multiply_operation": "multiply",
        "division_operation": "divider",
    },
)

graph.add_edge("multiply", END)
graph.add_edge("divider", END)

app = graph.compile()

result = app.invoke(
    {
        "num1": 10,
        "num2": 5,
        "opt1": "-",
        "num3": 3,
        "num4": 4,
        "opt2": "*",
    }
)
print(result)
