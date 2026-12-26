import operator
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langgraph.constants import START, END
from langgraph.graph import StateGraph

load_dotenv()

class AccumulatingState(TypedDict):
    messages: Annotated[list[str], operator.add]    # list concatenate when merged
    count: Annotated[int, operator.add]             # counts sum when merged

def demo_accumulating_state():
    def step_one(state: AccumulatingState) -> dict:
        return {
            "messages": ["Step 1 executed"],
            "count": 1
        }

    def step_two(state: AccumulatingState) -> dict:
        return {
            "messages": ["Step 2 executed"],
            "count": 1
        }

    graph = StateGraph(AccumulatingState)

    graph.add_node("step_one", step_one)
    graph.add_node("step_two", step_two)
    graph.add_edge(START, "step_one")
    graph.add_edge("step_one", "step_two")
    graph.add_edge("step_two", END)

    app = graph.compile()

    png_bytes =  app.get_graph().draw_mermaid_png()
    with open("accumulating_state.png", "wb") as f:
        f.write(png_bytes)

    result = app.invoke({
        "messages": [],
        "count": 0
    })

    print(result)

if __name__ == "__main__":
    demo_accumulating_state()