from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

parser = JsonOutputParser()

template = PromptTemplate(
    template="Summarize the research paper '{paper_input}' in a {style_input} style with a {length_input} explanation.\n{format_instructions}",
    input_variables=["paper_input", "style_input", "length_input"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = template | model | parser

result = chain.invoke({
    "paper_input": "The Impact of AI on Society",
    "style_input": "concise",
    "length_input": "detailed"
})

print(result)
