from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from pydantic import BaseModel

load_dotenv()

class QA(BaseModel):
    question: str
    answer: str

class State(BaseModel):
    input: str
    questions: list[QA]

class Questions(BaseModel):
     questions: list[str]

def exercise_first_langgraph():
    """
    EXERCISE: Create a LangGraph that:
    1. Takes a topic as input
    2. Node 1, Generates 3 questions about the topic
    3. Node 2, Answers one of the questions
    4. Returns both questions and answer
    """

    llm = init_chat_model(model="gpt-5.4-mini")

    def generate_questions(state: State):
        result = llm.with_structured_output(Questions).invoke(
            f"Generate 3 questions about the topic: {state.input}"
        )
        return {
            "questions": [QA(question=q, answer="") for q in result.questions]
        }

    class Choice(BaseModel):
        index: int
        answer: str

    def answer_question(state: State):
        numbered = "\n".join(f"{i}. {qa.question}" for i, qa in enumerate(state.questions))
        choice = llm.with_structured_output(Choice).invoke(
            f"Choose one of these questions and answer it. Return its number as index.\n{numbered}"
        )
        questions = list(state.questions)
        questions[choice.index] = QA(question=questions[choice.index].question, answer=choice.answer)
        return {"questions": questions}

    graph = StateGraph(State)
    graph.add_node("generate_questions", generate_questions)
    graph.add_node("answer_question", answer_question)

    graph.add_edge(START, "generate_questions")
    graph.add_edge("generate_questions", "answer_question")
    graph.add_edge("answer_question", END)

    app = graph.compile()

    result = app.invoke({"input": "LangGraph", "questions": []})

    for qa in result["questions"]:
        print(f"Q: {qa.question}")
        if qa.answer:
            print(f"A: {qa.answer}")


if __name__ == "__main__":
    exercise_first_langgraph()