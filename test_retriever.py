from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load the same embedding model used during ingestion
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load the saved FAISS index from disk
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True  # safe here since we created this file ourselves
)

# Create a retriever from the vectorstore
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})  # top 2 matches

# Test query
query = "How do I get my money back if I don't like the product?"
results = retriever.invoke(query)

print(f"Query: {query}\n")
for i, doc in enumerate(results):
    print(f"Result {i+1}:\n{doc.page_content}\n")