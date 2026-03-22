# Endee RAG Chatbot

A Python retrieval-augmented generation (RAG) demo built for the Endee evaluation task.

The app does three things:

1. Converts the notes in `data.txt` into embeddings.
2. Stores and searches those embeddings in Endee.
3. Uses the retrieved context to answer the user with OpenAI when a key is present, otherwise a local Hugging Face model.

## Problem Statement

Keyword search is weak for questions that use different wording than the source notes.
For example, a query like "How do embeddings work?" should still find notes about semantic search or vector similarity.

## Solution

This project uses RAG:

- Retrieval: find the most relevant notes by vector similarity.
- Generation: send the retrieved notes to an LLM for a final answer.

## Architecture

`User -> FastAPI backend -> Embedding model -> Endee vector database -> Retrieved context -> OpenAI or local LLM -> Answer`

## How Endee Is Used

Endee is the vector database layer in the project.

- The backend creates an index in Endee.
- Each note from `data.txt` is converted into an embedding and inserted into that index.
- When the user asks a question, the backend embeds the question and searches Endee for the most similar vectors.
- The returned passages are used as the context for the answer.

If Endee is not available, the backend falls back to local cosine similarity so the demo still runs. The primary path, however, is Endee.

## Project Structure

```text
endee/
  rag-chatbot/
    backend/
      app.py
      endee_client.py
    frontend/
      index.html
    data.txt
    requirements.txt
    README.md
    .env.example
```

## Setup

### 1. Fork the official Endee repo

Follow the evaluation instructions first:

- Star `https://github.com/endee-io/endee`
- Fork it to your GitHub account
- Use your fork as the base repository

### 2. Clone your fork

```bash
git clone https://github.com/<your-username>/endee.git
cd endee/rag-chatbot
```

### 3. Start Endee

On Windows, the simplest path is Docker Desktop.

```bash
docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data --name endee-server --restart unless-stopped endeeio/endee-server:latest
```

### 4. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 5. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Copy `.env.example` to `.env` and set your values.

- `OPENAI_API_KEY` is optional.
- If the key is missing, the app automatically falls back to a local LLM.

### 7. Run the backend

```bash
python backend/app.py
```

Open the app in your browser:

```text
http://127.0.0.1:8000
```

If you open `frontend/index.html` from a different dev server or directly from disk,
the UI still defaults to `http://127.0.0.1:8000`. You can also override the backend
URL with a query string like `?api=http://127.0.0.1:8000`.

## CLI Demo

If you want a simple terminal version of the search flow, run:

```bash
python app.py
```

## API Endpoints

### `GET /api/health`
Returns backend status, number of documents loaded, embedding backend, Endee state, and OpenAI state.

### `POST /chat`
Body:

```json
{
  "question": "What is RAG?"
}
```

Response includes:

- `answer`
- `context`
- `sources`
- `retrieval_source`
- `llm_source`
- `endee_status`

## Interview Talking Points

### What is RAG?
RAG means Retrieval-Augmented Generation. The system first retrieves relevant context from a knowledge base, then uses an LLM to generate the answer.

### Why use a vector database?
Vector databases search by meaning instead of exact words. That is why a query can match documents that use different wording but the same idea.

### Why Endee?
Endee is the retrieval layer in this project. It stores vectors, supports similarity search, and keeps the app focused on the exact use case the company asked for.

### What happens if Endee is down?
The backend falls back to local similarity search so the demo still runs. In the real submission, mention that Endee is the intended vector store and the fallback is only for resilience.

## Useful Files

- `backend/app.py` - FastAPI app and RAG orchestration
- `backend/endee_client.py` - Endee HTTP client
- `frontend/index.html` - Chat UI
- `data.txt` - Sample knowledge base

## Notes

- The backend uses Sentence Transformers when available.
- If the embedding model cannot be downloaded, it falls back to TF-IDF so the demo remains usable.
- OpenAI is optional; the project falls back to a local Hugging Face model when no key is set.
- If the local LLM cannot load, the backend still falls back to retrieval-only answers so the demo remains usable.

## Submission Checklist

- Fork the Endee repo
- Build the project inside your fork
- Push your code to GitHub
- Include a clean README
- Share the GitHub repo link for evaluation
