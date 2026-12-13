from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model="claude-opus-5-5", max_tokens=1024) #adding the model parameter to specify which Anthropic model to use. In this case, it is set to "claude-opus-5-5" and max_tokens will limit the number of tokens in the response. This model does not accept temperature.
result = model.invoke("What is the capital of France?")

print(result)