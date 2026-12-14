from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

#schema
class Review(BaseModel):
    
    key_points: list[str] = Field(description="The key points of the research paper")
    summary: str = Field(description="A brief summary of the research paper")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="The sentiment of the review")
    props:  Optional[list[str]] = Field(default=None, description="Additional properties or metadata related to the review")
    cons: Optional[list[str]] = Field(default=None, description="Additional properties or metadata related to the review")
    name: Optional[str] = Field(default=None, description="The name of the reviewer")

structured_output = model.with_structured_output(schema=Review)

result = structured_output.invoke("Please summarize the research paper 'The Impact of AI on Society' and provide a sentiment analysis.")
print(result)
    