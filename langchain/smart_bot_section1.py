from typing import List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import Field, BaseModel
from langsmith import traceable, Client

load_dotenv()

class QAResponse(BaseModel):
    answer: str = Field(description = "The answer to the user's question")
    confidence: str = Field(description = "Confidence level: low, medium or high")
    reasoning: str = Field(description = "The reasoning behind the answer provided")
    follow_up_questions: List[str] = Field(
        description = "A list of follow up questions related to the topic",
        default_factory=list
    )
    sources_needed: bool = Field(
        description="Indicates whether sources are needed for the answer.",
        default=False
    )

class SmartQABot:
    def __init__(self,
                 model_name="gpt-5.4-mini",
                 temperature=0.3
                 ):
        self.model = ChatOpenAI(
            model=model_name,
            temperature=temperature
        ).with_structured_output(QAResponse)

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a knowledgeable Q&A assistant.
                
                Your guidelines:
                - Answer questions accurately and concisely
                - Be honest about uncertainty - set confidence to low if unsure
                - Provide clear reasoning for your answers
                - Suggest relevant follow up questions
                - Indicate if external sources would help
                
                Always respond with accurate, helpful information.
                """
            ),
            ("human", "{question}")
        ])

        self.chain = self.prompt | self.model

    @traceable(name="ask_question", run_type="chain")
    def ask(self, question: str) -> QAResponse:
        try:
            response: QAResponse = self.chain.invoke({"question": question})
            return response
        except Exception as e:
            return QAResponse(
                answer="I'm sorry, I couldn't process your question at this time.",
                confidence="low",
                reasoning=str(e),
                follow_up_questions=["Could you please try again later?"],
                sources_needed=False
            )

    @traceable(name="ask_batch", run_type="chain")
    def ask_batch(self, questions: List[str]) -> List[QAResponse]:
        """Ask multiple questions in parallel."""
        inputs = [{"question": q} for q in questions]
        return self.chain.batch(inputs)

def demo_qa_bot():
    bot = SmartQABot()

    questions = [
        "What is the capital of France?",
        "Explain relativity theory",
        "How does photosynthesis work?"
    ]

    for question in questions:
        response: QAResponse = bot.ask(question)

        print(f"Question: {question}")
        print(f"Answer: {response.answer}")
        print(f"confidence: {response.confidence}")
        print(f"reasoning: {response.reasoning}")
        print(f"follow up questions: {response.follow_up_questions}")
        print(f"sources needed: {response.sources_needed}")

if __name__ == "__main__":
    demo_qa_bot()