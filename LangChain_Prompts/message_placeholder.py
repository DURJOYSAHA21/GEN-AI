from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chat_history = []

with open(Path(__file__).parent / 'chat_history.txt', 'r') as f:
    chat_history.extend(f.readlines())
    
    print(chat_history)
    
    prompt = chat_template.invoke({'chat_history': chat_history, 'query': 'Can you help me with my order?'})
    print(prompt)