# Automatic upper/lower bound guessing game.

import random
from typing import List, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    """State for the guessing loop."""

    name: str
    guesses: List[int]
    attempts: int
    lower_bound: int
    upper_bound: int
    number: int
    guessed: bool


def setup(state: AgentState) -> AgentState:
    """Initialize counters and choose the secret number."""

    state["attempts"] = 0
    state["guessed"] = False
    state["number"] = random.randint(state["lower_bound"], state["upper_bound"])
    return state


def guesser(state: AgentState) -> AgentState:
    """Make one random guess inside the current bounds."""

    state["guesses"].append(random.randint(state["lower_bound"], state["upper_bound"]))
    state["attempts"] += 1
    return state


def get_hint(state: AgentState) -> AgentState:
    """Update bounds based on whether the latest guess was high or low."""

    latest_guess = state["guesses"][state["attempts"] - 1]

    if latest_guess == state["number"]:
        print("\nHurray! you guessed the right number.\n")
        state["guessed"] = True
        return state

    if latest_guess < state["number"]:
        print("guess higher......")
        state["lower_bound"] = latest_guess
    elif latest_guess > state["number"]:
        print("guess lower......")
        state["upper_bound"] = latest_guess

    return state


def decide_loop(state: AgentState) -> str:
    """Tell LangGraph whether to loop back or exit."""

    if not state["guessed"] and state["attempts"] <= 7:
        return "loop"

    if state["attempts"] > 7:
        print("\nHawwww! you couldn't guess the number\n")

    return "exit"


graph = StateGraph(AgentState)
graph.add_node("setup", setup)
graph.add_node("guesser", guesser)
graph.add_node("hinter", get_hint)

graph.add_edge(START, "setup")
graph.add_edge("setup", "guesser")
graph.add_edge("guesser", "hinter")

# Conditional edge creates a loop until decide_loop returns "exit".
graph.add_conditional_edges(
    "hinter",
    decide_loop,
    {
        "loop": "guesser",
        "exit": END,
    },
)

agent = graph.compile()

result = agent.invoke(
    {
        "name": "Automatic Guesser Agent",
        "guesses": [],
        "lower_bound": 1,
        "upper_bound": 20,
    }
)
print(result)
