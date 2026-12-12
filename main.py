from dotenv import load_dotenv
from langchain_core import __version__ as core_version
from langchain_openai import ChatOpenAI

load_dotenv()

def main():
    print("Hello from my-production-agents!")
    llm = ChatOpenAI(model_name="gpt-5.4-mini")
    response = llm.invoke("Say setup complete! in one word")
    print(f"Response from ChatOpenAI: {response}")

if __name__ == "__main__":
    main()
