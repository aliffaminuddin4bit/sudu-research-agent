"""Step 5: the two tools the research agent can use.

A tool is a normal Python function. The @tool decorator turns it into something the
LLM can ask for. The LLM reads each tool's name and docstring to decide when to use it,
so the docstrings below are written for the LLM.
"""

from pathlib import Path

from langchain_core.tools import tool

# Folder with the small text documents used by read_document.
DATA_DIR = Path(__file__).parent / "data"

# A tiny fake "web". Each entry has keywords used for matching.
# This is a simulation: it needs no internet connection and no extra API key.
SIMULATED_WEB = [
    {
        "title": "What is an AI agent?",
        "snippet": "An AI agent uses an LLM to decide its next step, call tools and "
        "repeat until it can answer. It differs from a chatbot, which answers once.",
        "keywords": ["agent", "ai agent", "autonomous", "tool"],
    },
    {
        "title": "Introduction to LangGraph",
        "snippet": "LangGraph is a Python library for building stateful, multi-step LLM "
        "applications as graphs of nodes and edges.",
        "keywords": ["langgraph", "graph", "node", "edge"],
    },
    {
        "title": "Memory in LLM applications",
        "snippet": "LLMs do not remember past chats by themselves. Applications store "
        "the conversation state and send it back each turn.",
        "keywords": ["memory", "state", "checkpoint", "persistence", "conversation"],
    },
    {
        "title": "Retrieval-augmented generation (RAG)",
        "snippet": "RAG retrieves relevant documents first and gives them to the LLM, "
        "so answers are based on real sources instead of guesses.",
        "keywords": ["rag", "retrieval", "document", "source"],
    },
]


@tool
def search_web(query: str) -> str:
    """Search the web for short results about a research topic.

    Use this first to get a quick overview of a topic.
    Input: a short search query such as 'langgraph' or 'ai agent memory'.
    """
    query_lower = query.lower()
    matches = [
        item
        for item in SIMULATED_WEB
        if any(word in query_lower or query_lower in word for word in item["keywords"])
    ]
    if not matches:
        return f"No web results found for '{query}'. Try a different or shorter query."
    # Every result starts with a [source: ...] tag so the agent can cite where facts came from.
    return "\n\n".join(
        f"[source: web result \"{m['title']}\"]\n{m['snippet']}" for m in matches[:3]
    )


@tool
def read_document(name: str) -> str:
    """Read a saved research document by name and return its full text.

    Use this when you need more detail than the web search gives.
    Input: the document name without extension, such as 'langgraph'.
    """
    available = sorted(path.stem for path in DATA_DIR.glob("*.txt"))
    path = DATA_DIR / f"{name.strip().lower()}.txt"
    if not path.is_file():
        # Return a helpful message instead of crashing, so the agent can try again.
        return f"Document '{name}' not found. Available documents: {', '.join(available)}."
    return f"[source: document {path.name}]\n" + path.read_text(encoding="utf-8")
