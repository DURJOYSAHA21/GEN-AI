from langchain_core.prompts import ChatPromptTemplate, load_prompt


chat_template = ChatPromptTemplate([
    ("system", "You are a helpful{domain} expert."),
    ("human", "Please provide a detailed explanation of {topic}.")
])

prompt = chat_template.invoke({"domain": " AI", "topic": "the latest advancements in natural language processing"})
print(prompt)