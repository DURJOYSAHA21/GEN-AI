from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint #imports the ChatHuggingFace and HuggingFaceEndpoint classes from the langchain_huggingface module. The ChatHuggingFace class is used to create a chat model that can generate responses based on input prompts, while the HuggingFaceEndpoint class is used to connect to a specific Hugging Face model endpoint for text generation tasks.
from dotenv import load_dotenv
import os

load_dotenv()

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if not hf_token:
    raise ValueError("API key not found!")

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    huggingfacehub_api_token=hf_token,
    temperature=0.7,
    task="text-generation",
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of France?")
print(result.content)