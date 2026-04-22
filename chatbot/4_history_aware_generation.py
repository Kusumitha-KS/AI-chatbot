from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# Load FAISS DB
embeddings = OllamaEmbeddings(model="mistral")
db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)

# LLM (local)
model = OllamaLLM(model="mistral")

# Chat history
chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: Rewrite question (if history exists)
    if chat_history:
        messages = [
            SystemMessage(content="Rewrite the question to be standalone."),
        ] + chat_history + [
            HumanMessage(content=user_question)
        ]

        result = model.invoke(messages)
        search_question = result
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question

    # Step 2: Retrieve documents
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} documents:")
    for i, doc in enumerate(docs, 1):
        print(f"Doc {i}: {doc.page_content[:100]}...")

    # Step 3: Create prompt
    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question: {user_question}
"""

    # Step 4: Generate answer
    answer = model.invoke(prompt)

    # Step 5: Save chat history
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"\nAnswer: {answer}")
    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()