from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

#schema
class Review(TypedDict):
    
    key_points: Annotated[str, "The key points of the research paper"]
    summary: Annotated[str, "A brief summary of the research paper"]
    sentiment: Annotated[Literal["positive", "negative", "neutral"], "The sentiment of the review"]
    props: Annotated[Optional[list[str]], "Additional properties or metadata related to the review"]
    cons: Annotated[Optional[list[str]], "Additional properties or metadata related to the review"]
    name: Annotated[Optional[str], "The name of the reviewer"]

structured_output = model.with_structured_output(schema=Review) #in the case of using json schema we need to store the json schema in a variable and then pass it to the `with_structured_output` method. This is because the `with_structured_output` method expects a schema object, not a string representation of the schema. By storing the schema in a variable, we can easily pass it to the method and ensure that it is in the correct format.

result = structured_output.invoke("Please summarize the research paper 'The Impact of AI on Society' and provide a sentiment analysis.")
print(result)
    