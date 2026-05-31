import os
from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Keep secrets outside the source code. The app expects GEMINI_API_KEY in .env.
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

# This is the chat model used by the graph node below.
llm = ChatGoogleGenerativeAI(
    model="gemma-4-26b-a4b-it",
    api_key=api_key,
    request_timeout=30,
    retries=2,
)


class AgentState(TypedDict):
    """State passed through the graph.

    LangGraph sends this dictionary into every node. Here we only keep the
    current user message as a list of HumanMessage objects.
    """

    messages: List[HumanMessage]


def processor(state: AgentState) -> AgentState:
    """Send the latest human message to the LLM and print the response."""

    print("\nAI is thinking...")

    try:
        # The LLM receives the message list from state and returns an AIMessage.
        response = llm.invoke(state["messages"])
        print(f"\nAI: {response.content}\n")
    except Exception as error:
        print(f"\nLLM error: {error}\n")

    return state


# Build a very small graph: START -> processor -> END.
graph = StateGraph(AgentState)
graph.add_node("processor", processor)
graph.add_edge(START, "processor")
graph.add_edge("processor", END)

# compile() turns the graph definition into a runnable app.
agent = graph.compile()


# Keep invoking the graph until the user types exit.
while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    if not user_input:
        continue

    agent.invoke({"messages": [HumanMessage(content=user_input)]})
