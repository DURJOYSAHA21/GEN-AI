from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

chat_history = []
while True:
    user_input = input("User: ")
    chat_history.append({"role": "user", "content": user_input})    
    if user_input.lower() in ["exit", "quit"]:
        break
    result = model.invoke(user_input)
    chat_history.append({"role": "assistant", "content": result.text})
    print("AI:", result.text)
    
print("\nChat History:")
for message in chat_history:
    print(f"{message['role'].capitalize()}: {message['content']}")