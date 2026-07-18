import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# Load  (GROQ_API_KEY from .env)
load_dotenv()

# 1: Connect to Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# 2: Load the same embedding model + FAISS index used in ingestion
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3: Define the prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I'm not sure, please contact our support team directly."

Context:
{context}

Question: {question}

Answer:
""")

# 4: Function to format retrieved docs into a single string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 5: The RAG chain — retrieve -> format -> prompt -> LLM
def answer_question(question):
    docs = retriever.invoke(question)
    context = format_docs(docs)
    formatted_prompt = prompt.format(context=context, question=question)
    response = llm.invoke(formatted_prompt)
    return response.content

# 6: Simple terminal loop to test it
if __name__ == "__main__":
    print("FAQ Support Assistant (type 'exit' to quit)\n")
    while True:
        user_question = input("You: ")
        if user_question.lower() in ["exit", "quit"]:
            
            break
    
        answer = answer_question(user_question)
        print(f"Assistant: {answer}\n")