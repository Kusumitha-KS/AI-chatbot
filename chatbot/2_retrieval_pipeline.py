from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = OllamaEmbeddings(model="mistral")

db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)

query = "How much did Microsoft pay to acquire GitHub?"

retriever = db.as_retriever(search_kwargs={"k": 3})

docs = retriever.invoke(query)

print("🔍 Retrieved Documents:\n")
for d in docs:
    print(d.page_content)
    print("------")