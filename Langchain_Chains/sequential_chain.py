from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# Correct Hugging Face cache location
os.environ["HF_HOME"] = r"F:\Gen-AI\huggingface"


model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

pipe = pipeline(
    task="text-generation",
    model=model_id
)

llm = HuggingFacePipeline(
    pipeline=pipe
)

prompt1 = PromptTemplate(
    template="Generate a report on the topic '{topic}'",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 sentence summary of the report '{report}'",
    input_variables=["report"]
)

model = llm

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({
    "topic": "The Impact of AI on Society"
})

print(result)

chain.get_graph().print_ascii()