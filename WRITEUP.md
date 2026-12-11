# Write-up: Research Assistant Agent with LangGraph

Aliff Aminuddin, Electronics Engineering Technology student, UTeM

## 1. What I built
I built a small research assistant agent in Python using LangGraph and the Gemini API. You type a research topic. The agent chooses a tool by itself, reads what the tool returns, and answers based on that. It also remembers the chat, so I can ask follow-up questions without repeating the topic.

I am new to LangGraph, so I kept the design small on purpose and made sure I understood every part.

## 2. Graph diagram
```mermaid
graph TD;
    start([START]) --> planner(planner);
    planner --> researcher(researcher);
    researcher -- tool requested --> tools(tools: search_web, read_document);
    tools --> researcher;
    researcher -- research done --> responder(responder);
    responder --> finish([END]);
```

How it works:
- **State:** the list of messages (new messages are added, so the whole conversation stays in order) plus the latest `plan`.
- **planner node:** reads the conversation and writes a short plan of what to research. For a follow-up question it can say that no new research is needed.
- **researcher node:** Gemini with the tools attached. It follows the plan and either asks for a tool or says it is done.
- **tools node:** runs the tool that Gemini asked for and puts the result back into the state.
- **responder node:** writes the final answer using only the tool results, then adds a Sources list.
- **Conditional edge:** after the researcher, go to `tools` if a tool was requested, otherwise go to `responder`. After `tools`, the graph always goes back to the researcher so it can read the result.
- **Sources:** every tool result starts with a `[source: ...]` tag. The responder collects the tags from the current turn and prints them under the answer. I do this in code instead of asking Gemini, so the sources are always correct.
- **Memory:** a `MemorySaver` checkpointer saves the state after each step. The same `thread_id` means the same conversation.
- **Tools:** `search_web` (simulated search over a small list I wrote) and `read_document` (reads a text file from the `data/` folder).
- **Error handling:** if the Gemini call fails, the agent prints a friendly message and keeps running instead of crashing.

## 3. Design decisions and trade-offs
- **Graph instead of a simple loop, with three roles.** Planner, researcher and responder make the flow clear and easy to extend. The trade-off is more LLM calls per question, so it is slower and uses more of the free quota.
- **Sources added by code.** The tool results carry a source tag and the responder lists them, so Gemini cannot invent a source.
- **Simulated web search.** It needs no internet or extra API key, and the demo gives the same kind of result each time. The trade-off is that it only knows a few topics.
- **Two different tools.** Search gives a quick overview and `read_document` gives the detail. With two tools, it is easy to see in the demo which one the agent chooses.
- **MemorySaver in RAM.** It is the simplest way to show memory across turns. The trade-off is that the memory is lost when the program stops.
- **Catching errors inside the assistant node.** The chat continues after a failure. The trade-off is that I only show the error type, so debugging needs more digging.
- **Free Gemini tier.** My budget is zero. The trade-off is rate limits, and model names that can change (this happened to me, see below).

## 4. One challenge and how I solved it
**The agent answered from its own knowledge instead of my documents.**

In my first full test, I asked how an AI agent remembers a conversation. The agent called `search_web` three times but never called `read_document`. The answer looked good, but it included ideas like vector databases that are not in my documents. For a research assistant this is a problem, because the answer is not based on the sources.

I noticed it by comparing the printed tool calls with my documents. The cause was my system prompt. I had written to use `read_document` only "if needed", so Gemini decided it was not needed.

I made the prompt stricter:
- always use `read_document` on the most relevant document,
- answer only from the tool results,
- say "not found in my sources" instead of guessing,
- mention which tools were used.

After this, the agent called both tools, answered from the document and listed the tools it used. It also remembered the tools in a follow-up question. I only tried a few questions, so I do not claim it is perfect. A better test would compare the answers with the documents automatically.

Smaller problems I also met: the model `gemini-2.5-flash` was no longer available (I read the error from the bottom line and changed the model name), Gemini returned its text as a list of blocks (I wrote a small function to take only the text), and Gemini refused a request that ended with an AI message ("prefilling"), so the responder now ends its request with a user instruction. Gemini also sometimes returns an empty reply, so the responder tries once more before showing a message.

## 5. What I would improve with more time
- Replace the simulated search with real search or retrieval (embeddings and a vector store).
- Use a database checkpointer such as SQLite, so memory stays after restart.
- Add a step limit, and retry with waiting when there is a rate-limit error.
- Add automatic tests that check the answer is supported by the retrieved text.
- Show the source names in a fixed format in every answer.

## 6. How I worked
I used an AI coding assistant (Claude Code) to guide me step by step and to explain the LangGraph ideas. I typed and ran each step myself, tested it, and I can explain the code.
