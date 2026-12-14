from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser, format_instructions
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

# ----------- StrOutputParser ----------------------
# parser = StrOutputParser()
# prompt = ChatPromptTemplate.from_template("wire a short poem about {topic}")
# llm = init_chat_model(model="gpt-5.4-mini")
#
# chain = prompt | llm | parser
#
# response = chain.invoke({"topic": "nature"})
#
# print(isinstance(response, str))   # True

# ----------- JsonOutputParser ----------------------
# parser = JsonOutputParser()
# prompt = ChatPromptTemplate.from_template("Return a json object with 'name' and 'age' for: {description}")
# llm = init_chat_model(model="gpt-5.4-mini")
#
# chain = prompt | llm | parser
#
# response = chain.invoke({"description": "a 25 year old developer named Aleks"})
#
# print(response)   # True

# ----------- PydanticOutputParser ----------------------
# class Person(BaseModel):
#     name: str = Field(description="The person's name")
#     age: int = Field(description="The person's age")
#     occupation: str = Field(description="The person's occupation")
#
# parser = PydanticOutputParser(pydantic_object=Person)
#
# prompt = ChatPromptTemplate.from_template(
#     "Return a json object with 'name' and 'age' and 'occupation' for: {description}"
# ).partial(format_instructions=parser.get_format_instructions())
#
# llm = init_chat_model(model="gpt-5.4-mini")
# chain = prompt | llm | parser
#
# response = chain.invoke({"description": "a 35 year old developer named Maria"})
#
# print(response)   # True

# ----------- BEST WAY for structured output ----------------------
class MovieReview(BaseModel):
    title: str = Field(description="The title of the movie")
    review: str = Field(description="A brief review of the movie")
    rating: int = Field(description="The rating of the movie 1-10")

llm = init_chat_model(model="gpt-5.4-mini")
structured_llm = llm.with_structured_output(MovieReview)

response = structured_llm.invoke("Write a movie review for: Inception, a masterpiece, 9/10")

print(response)
