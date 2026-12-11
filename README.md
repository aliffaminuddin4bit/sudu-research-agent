# Research Assistant Agent (LangGraph)

A small research assistant built with Python and LangGraph. You give it a topic, it decides
which tools to use, reads the results and answers using only what the tools returned.
It remembers the conversation, so you can ask follow-up questions.

## What it does
- Takes a research topic or question as input.
- Uses two tools: `search_web` (simulated web search) and `read_document` (reads a text file from `data/`).
- Keeps the conversation state across turns (LangGraph checkpointer + `thread_id`).
- Lists the sources used under every answer.
- Handles errors without crashing (a failed LLM call returns a friendly message).

## Architecture
```mermaid
graph TD;
    start([START]) --> planner(planner);
    planner --> researcher(researcher);
    researcher -- tool requested --> tools(tools: search_web, read_document);
    tools --> researcher;
    researcher -- research done --> responder(responder);
    responder --> finish([END]);
```

- **planner node:** reads the conversation and writes a short research plan (or "No new research needed" for a follow-up).
- **researcher node:** an LLM that follows the plan and asks for tools.
- **tools node:** runs the requested tool and returns the result to the researcher.
- **responder node:** writes the final answer from the tool results and adds a **Sources** list.
- **conditional edge:** after the researcher, `tools_condition` routes to `tools` if a tool was requested, otherwise to `responder`.
- **state:** `ResearchState` = the list of messages (new messages are appended) plus the latest `plan`.
- **sources:** every tool result starts with a `[source: ...]` tag. The responder collects the tags of the current turn and prints them under the answer.
- **memory:** `MemorySaver` checkpointer saves the state after every step. The same `thread_id` continues the same conversation.

## Setup
Requires Python 3.10 or newer and a free Gemini API key from https://aistudio.google.com/apikey.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a file named `.env` in this folder (it is listed in `.gitignore`, never commit it):

```text
GOOGLE_API_KEY=your-key-here
```

## Run
```bash
python agent.py
```
Type a question and press Enter. Type `quit` to stop.

Example conversation:
1. `Research how LangGraph works` (planner writes a plan, researcher calls `search_web` then `read_document`, responder answers with sources)
2. `Explain the second thing you mentioned in simpler words` (answered from memory)
3. `What tools did you use for my first question?` (answered from memory)

### Test the error handling
This sets a wrong model name for one run, so the LLM call fails and the agent shows a friendly message:

```powershell
# Windows PowerShell
$env:GEMINI_MODEL="not-a-real-model"; python agent.py; Remove-Item Env:GEMINI_MODEL
```

### Other scripts
- `try_tools.py` tests the two tools without any LLM.
- `draw_graph.py` prints the graph as Mermaid text.

## Project files
| File | Purpose |
|---|---|
| `agent.py` | Graph definition, LLM setup, chat loop |
| `tools.py` | The two tools |
| `data/` | Small text documents used by `read_document` |
| `requirements.txt` | Pinned dependencies |

## Limits
- `search_web` is a simulation over a small built-in list, not a real web search.
- `MemorySaver` keeps memory in RAM only, so it is lost when the program stops.
- The model name (`gemini-3.5-flash-lite`) may change over time; set `GEMINI_MODEL` to use another one.
