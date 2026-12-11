"""Print the agent graph as Mermaid text (used for the architecture diagram)."""

from agent import graph

print(graph.get_graph().draw_mermaid())
