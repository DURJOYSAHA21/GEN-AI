from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatOpenAI()

template1 = PromptTemplate(
    template="Please summarize the research paper '{paper_input}' in a {style_input} style and provide a {length_input} explanation.",
    input_variables=["paper_input", "style_input", "length_input"]
)

template2 = PromptTemplate(
    template="Write in 5 sentences a summary of the research paper '{text}'",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({
    "paper_input": "The Impact of AI on Society",
    "style_input": "concise",
    "length_input": "detailed"
})

print(result)