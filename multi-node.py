from typing import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph

load_dotenv()

class MultiStateStep(TypedDict):
    input: str
    enhanced: str
    analyzed: str
    final: str

def demo_multi_node_graph():
    llm = init_chat_model("gpt-5.4-mini")

    def analyze_node(state: MultiStateStep) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content = f"Analyze the following input and summarize it in one sentence {state['input']}",
                )
            ]
        )

        return {
            "analyzed": response.content
        }

    def enhance(state: MultiStateStep) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content = f"Take the following analysis and enhance it with more details: {state['analyzed']}",
                )
            ]
        )

        return {
            "enhanced": response.content
        }

    def finalize(state: MultiStateStep) -> dict:
        response = llm.invoke(
            [
                HumanMessage(
                    content = f"Take the following enhanced analysis and finalize it into a concise summary: {state['enhanced']}",
                )
            ]
        )

        return {
            "final": response.content
        }

    graph = StateGraph(MultiStateStep)
    graph.add_node("analyze_node", analyze_node)
    graph.add_node("enhance_node", enhance)
    graph.add_node("finalize_node", finalize)

    graph.add_edge(START, "analyze_node")
    graph.add_edge("analyze_node", "enhance_node")
    graph.add_edge("enhance_node", "finalize_node")
    graph.add_edge("finalize_node", END)

    app = graph.compile()

    result = app.invoke({
        "input": "Artificial Intelligence",
        "analyzed": "",
        "enhanced": "",
        "final": ""
    })

    print(f"Analyzed: {result['analyzed']} \n\n")
    print(f"Enhanced: {result['enhanced']} \n\n")
    print(f"Final: {result['final']} \n\n")

if __name__ == "__main__":
    demo_multi_node_graph()

