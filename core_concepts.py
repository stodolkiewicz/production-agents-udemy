from ast import List

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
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

def demo_batch_execution():
    """Demonstrate batch execution for multiple inputs."""
    prompt = ChatPromptTemplate.from_template("Translate to French: {text}. Output translation ONLY and nothing else.")
    model = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()

    chain = prompt | model | parser

    inputs = [
        {"text": "Hello, how re you?"},
        {"text": "What is your name?"},
    ]

    results: List[str] = chain.batch(inputs)

    for text in zip(inputs, results):
        print(f"Input: {text[0]["text"]} => Output: {text[1]}")

def demo_streaming():
    """Demonstrate streaming for real-time output"""
    prompt = ChatPromptTemplate.from_template("Write a 10 lines haiku about: {topic}")
    model = ChatOpenAI(model="gpt-4o-mini")
    parser = StrOutputParser()
    chain = prompt | model | parser

    print("Streaming output: ")
    for chunk in chain.stream({"topic": "nature"}):
        print(chunk, end="", flush=True)

def demo_schema_inspection():
    """Demonstrate input/output schema inspection."""
    prompt = ChatPromptTemplate.from_template(
        "Summarize the following text: {text}"
    )
    model = ChatOpenAI(model="gpt-5.4-mini", temperature=0.7)
    parser = StrOutputParser()

    chain = prompt | model | parser

    input_schema = chain.input_schema.model_json_schema()
    output_schema = chain.output_schema.model_json_schema()

    print(f"Input Schema: {input_schema}")
    print(f"Output Schema: {output_schema}")

def exercise_first_chain():
    """
    EXERCISE: create a chain that:
    1. takes a product name and target audience
    2. generates a marketing tagline
    3. returns just the tagline as a string

    Test with: product="AI Course", audience="developers"
    """

    prompt = ChatPromptTemplate.from_template(
        """Given the product: {product} and target audience: {audience}, create a tagline. Answer ONLY with a tagline."""
    )
    model = init_chat_model(model="gpt-5.4-mini")
    parser = StrOutputParser()

    chain = prompt | model | parser

    result = chain.invoke({"product": "AI Course", "audience": "developers"})
    print(f"tagline: {result}")

    return result

if __name__ == "__main__":
    demo_basic_chain()
    # demo_batch_execution()
    # demo_streaming()
    # demo_schema_inspection()
    # exercise_first_chain()