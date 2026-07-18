from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1: Load the FAQ file
loader = TextLoader("data/faqs.txt", encoding="utf-8")
documents = loader.load()
print(f"Loaded {len(documents)} document(s)")

# Normalize Windows line endings
documents[0].page_content = documents[0].page_content.replace("\r\n", "\n")

# 2: Split into chunks
splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=200,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

# 3: Create embeddings (runs locally, no API call)
print("Loading embedding model... (first run downloads it, may take a minute)")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4: Build FAISS vector store from chunks + embeddings
vectorstore = FAISS.from_documents(chunks, embeddings)

# 5: Save the vector store to disk so we don't have to rebuild it every time
vectorstore.save_local("faiss_index")
print("Vector store created and saved to 'faiss_index/'")