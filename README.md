# AI Customer Support Assistant

A CLI-based customer support assistant built with LangChain and Groq that answers frequently asked customer questions using a Retrieval-Augmented Generation (RAG) pipeline.

## How It Works

1. Customer FAQs are stored in `data/faqs.txt`.
2. The FAQ text is split into chunks and converted into embeddings using a local Hugging Face model (`all-MiniLM-L6-v2`).
3. Embeddings are stored in a FAISS vector database for fast similarity search.
4. When a user asks a question, the most relevant FAQ chunks are retrieved and passed as context into a prompt template.
5. The Groq LLM (`llama-3.1-8b-instant`) generates a grounded answer using only the retrieved context — if the answer isn't found in the FAQs, it responds that it's unsure rather than guessing.

## Tech Stack

- LangChain (orchestration)
- Groq API (LLM inference)
- FAISS (vector database)
- Hugging Face Sentence Transformers (embeddings)
- Python

## Project Structure

├── data/
│   └── faqs.txt          # Knowledge base source
├── faiss_index/          # Generated vector store (created by ingest.py)
├── ingest.py              # Builds the FAISS index from FAQ data
├── chatbot.py             # Main CLI application
├── requirements.txt
├── .env.example
└── README.md


## Setup Instructions

### 1. Clone the repository

git clone https://github.com/pratham-kamble/Week-2-AI-CustomerSupportAgent
cd <repo-folder>


### 2. Create and activate a virtual environment

python -m venv .venv
.venv\Scripts\Activate

### 3. Install dependencies

pip install -r requirements.txt

### 4. Set up environment variables
Copy `.env.example` to `.env` and add your Groq API key:

GROQ_API_KEY=your_actual_key_here

Get a free API key at https://console.groq.com

### 5. Build the knowledge base
This reads `data/faqs.txt`, creates embeddings, and saves a FAISS index to disk:

python ingest.py

### 6. Run the assistant

python chatbot.py