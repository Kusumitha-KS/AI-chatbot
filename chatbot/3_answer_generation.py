from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS

embeddings = OllamaEmbeddings(model="mistral")

db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)

query = "How much did Microsoft pay to acquire GitHub?"

retriever = db.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke(query)

context = "\n".join([doc.page_content for doc in docs])

prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question: {query}
"""

llm = OllamaLLM(model="mistral")

response = llm.invoke(prompt)

print("\n  Answer:\n")
print(response)