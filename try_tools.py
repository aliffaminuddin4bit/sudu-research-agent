"""Quick manual test of the two tools, without any LLM."""

from tools import read_document, search_web

print("--- search_web('langgraph') ---")
print(search_web.invoke({"query": "langgraph"}))

print("\n--- search_web('banana') (no match, should not crash) ---")
print(search_web.invoke({"query": "banana"}))

print("\n--- read_document('memory') ---")
print(read_document.invoke({"name": "memory"}))

print("\n--- read_document('missing') (should list available documents) ---")
print(read_document.invoke({"name": "missing"}))
