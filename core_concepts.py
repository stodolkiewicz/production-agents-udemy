from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def demo_basic_chain():
    """Demonstrates a basic chain using LCEL and Runnables."""

    # component 1: Define the prompt template using LCEL
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant. Answer in 1 sentence: {question}"
    )

    model = ChatOpenAI(model="gpt-5.4-mini", temperature=0.7)

    parser = StrOutputParser()

    chain = prompt | model | parser

    # Execute the chain with an input
    result = chain.invoke({"question": "What is langchain?"})
    print(f"Response: {result}")

    return chain

if __name__ == "__main__":
    demo_basic_chain()