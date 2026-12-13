from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = "Who is the god of cricket?"
doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

print(cosine_similarity([query_embedding], doc_embeddings)) #this will print the cosine similarity scores between the query embedding and each document embedding. The output will be a 2D array where each element represents the similarity score between the query and a document.
print(cosine_similarity([query_embedding], doc_embeddings)[0]) #this will print the cosine similarity scores between the query embedding and each document embedding. The output will be a 1D array where each element represents the similarity score between the query and a document. because we are only interested in the first row of the 2D array, which contains the similarity scores for the query against all documents.

scores = cosine_similarity([query_embedding], doc_embeddings)[0]

print(list(enumerate(scores))) #this will print a list of tuples where each tuple contains the index of the document and its corresponding similarity score with the query. The output will look like [(0, score0), (1, score1), ..., (n, scoren)] where n is the number of documents and scorei is the similarity score between the query and document i.
print(sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)) #this will print a sorted list of tuples where each tuple contains the index of the document and its corresponding similarity score with the query. The list is sorted in descending order based on the similarity scores, so the document with the highest similarity score will be first in the list. The output will look like [(index_highest, score_highest), (index_second_highest, score_second_highest), ..., (index_lowest, score_lowest)].


index, score = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)[0] #this line of code retrieves the index and score of the document that has the highest similarity score with the query. It does this by sorting the list of tuples (index, score) in descending order based on the similarity scores and then selecting the first tuple from the sorted list. The index variable will hold the index of the most similar document, and the score variable will hold its corresponding similarity score.
print(query) 
print(documents[index]) 