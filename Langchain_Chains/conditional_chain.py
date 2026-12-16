from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated, Optional, Literal
from langchain_core.runnables import RunnableParallel,RunnableBranch, RunnableLambda
import os

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")
parser = StrOutputParser()


class Feedback(BaseModel):
    feedback: str = Field(description="The feedback provided by the user")
    rating: int = Field(ge=1, le=5, description="The rating given by the user (1-5)")
    comments: Optional[str] = Field(default=None, description="Additional comments from the user")
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the feedback")
    
parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)
chain1 = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment")
)

chain = chain1 | branch_chain

print(chain.invoke({'feedback': 'This is a beautiful phone'}))

chain.get_graph().print_ascii()