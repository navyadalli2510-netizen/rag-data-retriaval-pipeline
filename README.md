# RAG Data Retrieval Pipeline with Different Retrieval Strategies

A beginner-friendly Python project that retrieves relevant text chunks from a ChromaDB vector database using multiple retrieval strategies.

## Features

- Load `.txt` and `.pdf` files.
- Split documents into chunks.
- Generate embeddings using FastEmbed (`BAAI/bge-small-en-v1.5`).
- Store document chunks, embeddings, and metadata in ChromaDB.
- Connect to ChromaDB through its HTTP REST API.
- Compare five retrieval approaches:
  1. Semantic Similarity Search
  2. Similarity Search with Distance Scores
  3. Maximal Marginal Relevance (MMR)
  4. Metadata-filtered Semantic Search
  5. Keyword/Document-content Search
- Streamlit graphical interface.
- Command-line interface.
- Automated unit tests.

## Technologies Used

- Python
- Streamlit
- ChromaDB
- Docker
- FastEmbed
- NumPy
- Requests
- Pytest
- PyPDF

## Project Structure

```text
rag-data-retrieval-pipeline/
├── data/
│   └── sample.txt
├── retrieval/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── strategies.py
├── tests/
│   └── test_retrieval.py
├── .gitignore
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.10 or later
- Docker Desktop
- Git (for cloning the repository)

## Setup Instructions (Windows PowerShell)

### 1. Clone the repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd rag-data-retrieval-pipeline
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the ChromaDB server using Docker

Make sure Docker Desktop is running.

For a new setup:

```powershell
docker run -d --name chroma-retrieval -p 8000:8000 chromadb/chroma:latest
```

If the container already exists but is stopped:

```powershell
docker start chroma-retrieval
```

Verify the server:

```powershell
python -c "import requests; print(requests.get('http://localhost:8000/api/v2/heartbeat').status_code)"
```

Expected output:

```text
200
```

## Add Documents

Place `.txt` or `.pdf` files inside the `data` folder.

Run the ingestion command:

```powershell
python main.py ingest
```

Alternatively, upload documents directly through the Streamlit application.

## Run the Streamlit Application

```powershell
streamlit run app.py
```

The application allows users to upload documents, select retrieval strategies, and view retrieved text chunks.

## Run Retrieval from Terminal

### Similarity Search

```powershell
python main.py search "What is machine learning?" --strategy similarity --k 3
```

### Similarity Search with Score

```powershell
python main.py search "What is machine learning?" --strategy score --k 3
```

### MMR Search

```powershell
python main.py search "What is machine learning?" --strategy mmr --k 3
```

### Keyword Search

```powershell
python main.py search "What is machine learning?" --strategy keyword --keyword learning --k 3
```

Metadata-filtered search is available through the Streamlit interface by entering a source filename.

## Retrieval Strategies

**1. Similarity Search**

Converts the query into an embedding and retrieves the nearest document vectors.

**2. Similarity Search with Score**

Returns relevant chunks along with their ChromaDB distance scores. Lower distance indicates closer vectors; distance is not a probability.

**3. Maximum Marginal Relevance (MMR)**

Balances query relevance and diversity to avoid returning repetitive chunks.

**4. Metadata-filtered Search**

Restricts semantic retrieval to documents matching selected metadata, such as a source filename.

**5. Keyword Search**

Uses ChromaDB document-content filtering to retrieve chunks containing a specified keyword.

## Database Configuration

- ChromaDB runs as a Docker container.
- The application communicates with ChromaDB through its HTTP REST API.
- The server is accessed at `http://localhost:8000`.
- The collection stores document chunks, embeddings, and metadata.
- Keep the Docker container running while using the application.
- The database data is maintained inside the Docker container. Removing the container can remove its stored data.

## Important Notes

- The first embedding run may download the FastEmbed model and take some time.
- Documents must be ingested before searching.
- A fresh setup requires starting the ChromaDB Docker container.
- This project retrieves relevant source chunks; it does not generate final answers using an LLM.

## Run Tests

```powershell
python -m pytest -v
```

## Expected Result

The project supports five retrieval strategies through its Streamlit interface and provides command-line retrieval functionality with automated tests.
