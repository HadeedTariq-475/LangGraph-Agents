import os
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")


# The chat model answers the final user question.
# temperature=0 makes the response more deterministic, which is useful for RAG.
llm = ChatGoogleGenerativeAI(
    model="gemma-4-26b-a4b-it",
    api_key=api_key,
    temperature=0,
    request_timeout=30,
    retries=2,
)

# The embedding model converts PDF chunks and user queries into vectors.
# It uses the same Gemini API key as the LLM.
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    api_key=api_key,
)


base_dir = os.path.dirname(__file__)
pdf_path = os.path.join(base_dir, "Stock_Market_Performance_2024.pdf")

# Fail early with a clear message if the document is missing.
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")


# Load the PDF pages into LangChain Document objects.
pdf_loader = PyPDFLoader(pdf_path)

try:
    pages = pdf_loader.load()
    print(f"PDF has been loaded and has {len(pages)} pages")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise


# Split the PDF into overlapping chunks so retrieval can find focused context.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
pages_split = text_splitter.split_documents(pages)

persist_directory = base_dir
collection_name = "stock_market"

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)


try:
    # Chroma stores the embedded chunks and lets us search them by similarity.
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    print("Created ChromaDB vector store!")
except Exception as e:
    print(f"Error setting up ChromaDB: {str(e)}")
    raise


# The retriever returns the top matching PDF chunks for a user query.
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5},
)


@tool
def retriever_tool(query: str) -> str:
    """Search the Stock Market Performance 2024 PDF and return relevant text."""

    docs = retriever.invoke(query)

    if not docs:
        return "I found no relevant information in the Stock Market Performance 2024 document."

    results = []
    for i, doc in enumerate(docs):
        results.append(f"Document {i + 1}:\n{doc.page_content}")

    return "\n\n".join(results)


tools = [retriever_tool]
tools_dict = {our_tool.name: our_tool for our_tool in tools}

# The LLM can now decide when it needs retrieval before answering.
llm = llm.bind_tools(tools)


class AgentState(TypedDict):
    """Graph state that accumulates chat and tool messages."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


def should_continue(state: AgentState) -> bool:
    """Continue to the retriever node if the last LLM response has tool calls."""

    result = state["messages"][-1]
    return hasattr(result, "tool_calls") and len(result.tool_calls) > 0


system_prompt = """
You are an intelligent AI assistant who answers questions about Stock Market Performance in 2024 based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about the stock market performance data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""


def call_llm(state: AgentState) -> AgentState:
    """Call the LLM with the system prompt and current graph messages."""

    messages = list(state["messages"])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)

    return {"messages": [message]}


def take_action(state: AgentState) -> AgentState:
    """Execute retrieval tool calls requested by the LLM."""

    tool_calls = state["messages"][-1].tool_calls
    results = []

    for tool_call in tool_calls:
        query = tool_call["args"].get("query", "")
        print(f"Calling Tool: {tool_call['name']} with query: {query or 'No query provided'}")

        if tool_call["name"] not in tools_dict:
            print(f"\nTool: {tool_call['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        else:
            result = tools_dict[tool_call["name"]].invoke(query)
            print(f"Result length: {len(str(result))}")

        # ToolMessage sends the retrieval result back to the exact tool call.
        results.append(
            ToolMessage(
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
                content=str(result),
            )
        )

    print("Tools Execution Complete. Back to the model!")
    return {"messages": results}


graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

# RAG loop: ask the LLM, retrieve if needed, then ask the LLM again.
graph.add_conditional_edges(
    "llm",
    should_continue,
    {
        True: "retriever_agent",
        False: END,
    },
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()


def running_agent():
    """Run the RAG agent in a terminal loop."""

    print("\n=== RAG AGENT===")

    while True:
        user_input = input("\nWhat is your question: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            break

        if not user_input:
            continue

        messages = [HumanMessage(content=user_input)]
        result = rag_agent.invoke({"messages": messages})

        print("\n=== ANSWER ===")
        print(result["messages"][-1].content)


running_agent()
