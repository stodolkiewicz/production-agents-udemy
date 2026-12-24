from typing import TypedDict

from dotenv import load_dotenv
from langgraph.constants import START, END
from langgraph.graph import StateGraph

load_dotenv()

class SimpleState(TypedDict):
    input: str
    output: str
    step: int

def demo_simple_graph():

    # define node functions
    def process(state: SimpleState) -> dict:
        # simple processing logic, for demo purposes
        return {
            "output": state["input"].upper(),
            "step": state["step"] + 1
        }

    # create graph
    graph = StateGraph(SimpleState)

    # add nodes
    graph.add_node("process", process)

    # add edges
    graph.add_edge(START, "process")
    graph.add_edge("process", END)

    # execute graph / compile
    app = graph.compile()

    png_bytes = app.get_graph().draw_mermaid_png()
    with open("graph.png", "wb") as f:
        f.write(png_bytes)

    # run app
    result = app.invoke({
        "input": "hello",
        "output": "",
        "step": 0
    })

    print(f"Simple graph result: {result}")

if __name__ == "__main__":
    demo_simple_graph()