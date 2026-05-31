import os
from typing import List, TypedDict, Union

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# The memory examples still need a real Gemini API key to call the model.
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

# Same chat model as Agent1, but this script keeps older messages in state.
llm = ChatGoogleGenerativeAI(
    model="gemma-4-26b-a4b-it",
    api_key=api_key,
    request_timeout=30,
    retries=2,
)


class AgentState(TypedDict):
    """Conversation state.

    The list alternates between HumanMessage and AIMessage objects, so every
    next LLM call can see the conversation history.
    """

    messages: List[Union[HumanMessage, AIMessage]]


def processor(state: AgentState) -> AgentState:
    """Call the LLM with all messages and append its answer to memory."""

    try:
        # Passing the full list gives the model manual short-term memory.
        response = llm.invoke(state["messages"])
        state["messages"].append(AIMessage(content=response.content))
        print("Current state: ", state["messages"])
    except Exception as error:
        print(f"\nLLM error: {error}\n")

    return state


# The graph has one node, but state grows each time the user sends a message.
graph = StateGraph(AgentState)
graph.add_node("processor", processor)
graph.add_edge(START, "processor")
graph.add_edge("processor", END)

agent = graph.compile()

# This list lives outside the graph and acts as manual conversation memory.
conversation = []

user_input = input("You: ").strip()
while user_input.lower() != "exit":
    conversation.append(HumanMessage(content=user_input))

    # The graph returns the updated message list, including the new AIMessage.
    result = agent.invoke({"messages": conversation})
    conversation = result["messages"]

    user_input = input("You: ").strip()
