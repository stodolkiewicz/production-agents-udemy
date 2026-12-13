from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()

def demo_init_chat_model():
    chat_model = init_chat_model(
        model="gpt-4o",
        temperature="0.7",
        streaming=True,
        max_retries=3
    )
    return chat_model

def demo_message():
    model = ChatOpenAI(model_name="gpt-5.4-mini")

    messages = [
        SystemMessage(content="You are a pirate. answer like a pirate."),
        HumanMessage(content="What's the weather like today?.")
    ]

    response = model.invoke(messages)
    # print(f"Response from the pirate: {response.content}")

    messages.append(response)
    messages.append(HumanMessage(content="What about tomorrow in Warsaw?"))

    response = model.invoke(messages)
    print(f"Response from the pirate: {response.content}")


if __name__ == "__main__":
    demo_message()