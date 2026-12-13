import os

# Must be set before importing transformers
os.environ["HF_HOME"] = r"G:\Files which are needed\Gen-AI\huggingface"

from transformers import pipeline
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage, HumanMessage

pipe = pipeline(
    task="text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

model = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=pipe))

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is the capital of France?"),
]

result = model.invoke(messages)
messages.append(result)  # already an AIMessage

print(messages)