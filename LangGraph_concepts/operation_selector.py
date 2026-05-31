import math
from typing import List, Literal, TypedDict

from langgraph.graph import StateGraph


class AgentState(TypedDict):
    """State for an operation-selection example."""

    values: List[int]
    name: str
    operation: Literal["+", "*"]
    result: str


def processor_node(state: AgentState) -> AgentState:
    """Choose a calculation based on the operation field."""

    if state["operation"] == "+":
        state["result"] = f"Hey {state['name']}! Your sum is {sum(state['values'])}"
    elif state["operation"] == "*":
        state["result"] = f"Hey {state['name']}! Your product is {math.prod(state['values'])}"
    else:
        state["result"] = f"Hey {state['name']}! Kindly choose right operator."

    return state


graph = StateGraph(AgentState)
graph.add_node("processor", processor_node)
graph.set_entry_point("processor")
graph.set_finish_point("processor")

agent = graph.compile()

# Change operation to "+" or "*" to see the node produce a different result.
answer = agent.invoke(
    {
        "values": [1, 2, 3, 4],
        "name": "Hadeed",
        "operation": "*",
    }
)
print(answer["result"])
