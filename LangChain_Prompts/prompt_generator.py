from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template="Please summarize the research paper '{paper_input}' in a {style_input} style and provide a {length_input} explanation."
)


template.save("template.json")