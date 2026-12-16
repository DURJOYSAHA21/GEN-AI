from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

parser = StrOutputParser()

prompt= PromptTemplate(
    template="Generate 5 interesting facts about {topic}.",
    input_variables=["topic"],
    
)

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")



chain=prompt | model | parser
result = chain.invoke({"topic":"The Impact of AI on Society"})
print(result)

chain.get_graph().print_ascii()