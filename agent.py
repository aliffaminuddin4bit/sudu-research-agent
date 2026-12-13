"""Research assistant agent built with LangGraph.

Graph:
    START -> planner -> researcher --(tool requested?)--> tools -> researcher ...
                                   \\--(no)--> responder -> END

- planner:    decides what needs to be researched (a short plan, stored in the state).
- researcher: an LLM that can call the tools (search_web, read_document).
- tools:      runs the requested tool and returns the result.
- responder:  writes the final answer from the tool results and lists the sources.
"""

import os
import re

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import read_document, search_web

# Read GOOGLE_API_KEY from the .env file so the key never appears in the code.
load_dotenv()

TOOLS = [search_web, read_document]

# The model name can be changed with the GEMINI_MODEL environment variable
# (useful for testing the error handling below).
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
llm = ChatGoogleGenerativeAI(model=MODEL_NAME)
llm_with_tools = llm.bind_tools(TOOLS)  # tells the model which tools exist

PLANNER_PROMPT = SystemMessage(
    content=(
        "You are the planner of a research assistant. Read the conversation and write a "
        "short plan (max 3 bullet points) of what to research for the latest user message. "
        "Available sources: web search, and documents named ai_agents, langgraph, memory. "
        "If the latest message is a follow-up that earlier results already answer, say "
        "'No new research needed'. Output only the plan."
    )
)

RESEARCHER_PROMPT = (
    "You are the researcher of a research assistant. Follow the plan. First use "
    "search_web for a quick overview, then ALWAYS use read_document on the most relevant "
    "document (names: ai_agents, langgraph, memory). If the plan says no new research is "
    "needed, do not call tools. When you have enough information, reply with just 'done'.\n\n"
    "Plan:\n{plan}"
)

RESPONDER_PROMPT = SystemMessage(
    content=(
        "You are the responder of a research assistant. Write a short, clear answer to the "
        "latest user message: one paragraph of at most 4 sentences, with no bullet lists, "
        "headings or 'Here is how it works' section. For research facts, use ONLY the tool results in the "
        "conversation. If they do not contain a needed fact, say 'not found in my sources' "
        "instead of guessing. Questions about the conversation itself (what you said earlier, "
        "which sources or tools you used) must be answered from the earlier messages and the "
        "'Sources:' lists in them. Do not write a sources list in your own answer: it is "
        "added automatically."
    )
)


class ResearchState(MessagesState):
    """State shared by all nodes.

    messages (from MessagesState): the whole conversation. New messages are appended.
    plan: the latest plan written by the planner node.
    """

    plan: str


def to_text(content) -> str:
    """Gemini may return a list of content blocks; keep only the plain text."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def friendly_error(error: Exception) -> AIMessage:
    """Error handling: a readable message instead of a crash (no tool call inside)."""
    return AIMessage(
        content=(
            f"Sorry, I could not reach the language model ({type(error).__name__}). "
            "Please try again in a moment."
        )
    )


def latest_turn_messages(messages: list) -> list:
    """Messages from the latest user question onward (used to collect this turn's sources)."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def planner_node(state: ResearchState) -> dict:
    """Node 1: write a short research plan for the latest question."""
    try:
        reply = llm.invoke([PLANNER_PROMPT] + state["messages"])
        return {"plan": to_text(reply.content).strip()}
    except Exception:
        return {"plan": "Search the web, then read the most relevant document."}


def researcher_node(state: ResearchState) -> dict:
    """Node 2: the LLM follows the plan and either asks for a tool or says it is done."""
    prompt = SystemMessage(content=RESEARCHER_PROMPT.format(plan=state.get("plan", "")))
    try:
        reply = llm_with_tools.invoke([prompt] + state["messages"])
    except Exception as error:  # quota, network, wrong model name, ...
        reply = friendly_error(error)
    return {"messages": [reply]}


def responder_node(state: ResearchState) -> dict:
    """Node 3: write the final answer, then add the sources used in this turn."""
    messages = state["messages"]
    # If the researcher already failed, keep that friendly error as the final answer.
    if messages and isinstance(messages[-1], AIMessage) and to_text(
        messages[-1].content
    ).startswith("Sorry, I could not reach"):
        return {}
    try:
        # Gemini needs the last turn to be a user message, so we end with an instruction.
        question = next(
            (to_text(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)), ""
        )
        final_request = HumanMessage(
            content=f"Now write the final answer to my latest question: {question}"
        )
        answer = ""
        for _ in range(3):  # Gemini sometimes returns an empty reply, so try again
            reply = llm.invoke([RESPONDER_PROMPT] + messages + [final_request])
            answer = to_text(reply.content).strip()
            if answer:
                break
        if not answer:
            answer = "Sorry, I could not write an answer this time. Please ask again."
    except Exception as error:
        return {"messages": [friendly_error(error)]}

    # Sources: collected from the [source: ...] tags in this turn's tool results.
    sources = []
    for message in latest_turn_messages(messages):
        if isinstance(message, ToolMessage):
            for tag in re.findall(r"\[source: ([^\]]+)\]", to_text(message.content)):
                if tag not in sources:
                    sources.append(tag)
    if sources:
        answer += "\n\nSources:\n" + "\n".join(f"- {source}" for source in sources)
    return {"messages": [AIMessage(content=answer)]}


builder = StateGraph(ResearchState)
builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
# ToolNode runs the tool the LLM asked for. handle_tool_errors=True means that if a tool
# raises an error, the error text is sent back to the LLM instead of crashing the graph.
builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
builder.add_node("responder", responder_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
# Conditional edge: if the researcher asked for a tool go to "tools", otherwise "responder".
builder.add_conditional_edges("researcher", tools_condition, {"tools": "tools", END: "responder"})
builder.add_edge("tools", "researcher")  # after a tool runs, the researcher reads the result
builder.add_edge("responder", END)

# The checkpointer saves the state after every step. Together with a thread_id it gives
# the agent memory across turns. MemorySaver keeps it in RAM (lost when the program stops).
graph = builder.compile(checkpointer=MemorySaver())


def run(question: str, thread_id: str = "demo") -> None:
    """Run the graph and print each step so we can see what the agent does.

    The same thread_id continues the same conversation; a new thread_id starts fresh.
    """
    config = {"configurable": {"thread_id": thread_id}}
    final_text = ""
    for update in graph.stream(
        {"messages": [HumanMessage(content=question)]}, config, stream_mode="updates"
    ):
        for node_name, output in update.items():
            if node_name == "planner":
                print(f"[planner] plan: {output['plan']}")
            elif node_name == "researcher":
                message = output["messages"][-1]
                for call in getattr(message, "tool_calls", []) or []:
                    print(f"[researcher] asks for tool: {call['name']}({call['args']})")
            elif node_name == "tools":
                message = output["messages"][-1]
                print(f"[tools] {message.name} returned {len(to_text(message.content))} characters")
            elif node_name == "responder" and output and output.get("messages"):
                final_text = to_text(output["messages"][-1].content)
            if node_name == "researcher" and not (output["messages"][-1].tool_calls):
                last = to_text(output["messages"][-1].content)
                if last.startswith("Sorry, I could not reach"):
                    final_text = last
    print("\nFINAL ANSWER:\n" + final_text)


if __name__ == "__main__":
    # Simple chat loop. Type 'quit' to stop. All turns share one thread_id,
    # so the agent remembers what was said earlier.
    print("Research assistant ready. Type a topic or question ('quit' to stop).")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input:
            run(user_input)
