from typing import List, TypedDict

from langgraph.graph import StateGraph


class AgentState(TypedDict):
    """State can hold multiple input values, not just one string."""

    values: List[int]
    name: str
    result: str


def processor_node(state: AgentState) -> AgentState:
    """Read multiple fields from state and write a computed result."""

    state["result"] = f"Hey {state['name']}! Your sum is {sum(state['values'])}"
    return state


graph = StateGraph(AgentState)
graph.add_node("processor", processor_node)
graph.set_entry_point("processor")
graph.set_finish_point("processor")

agent = graph.compile()

# The input dictionary must match the fields declared in AgentState.
answer = agent.invoke({"values": [1, 2, 3, 4], "name": "Hadeed"})
print(answer["result"])
