from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

def load_documents(path="data"):
    loader = DirectoryLoader(
        path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8-sig"} 
    )
    return loader.load()
def split_documents(documents):
    splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    
    print("Total chunks created:", len(chunks))  
    return chunks
def create_vector_store(chunks):
    embeddings = OllamaEmbeddings(model="mistral")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local("faiss_db")
    return db

if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    create_vector_store(chunks)
    print("✅ Ingestion completed")