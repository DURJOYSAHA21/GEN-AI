from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt


load_dotenv()

st.title("LangChain Google Generative AI Chat Model")
st.header("This is a simple Streamlit app to demonstrate the use of LangChain's ChatGoogleGenerativeAI model.")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = load_prompt("template.json") #loads the prompt template from the "template.json" file that was saved earlier. This template will be used to format the input variables into a complete prompt for the model.

prompt = template.format(paper_input=paper_input, style_input=style_input, length_input=length_input)


if st.button("Summmarize"):
    model = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.7
    )
    result = model.invoke(prompt)
    st.write(result.text)