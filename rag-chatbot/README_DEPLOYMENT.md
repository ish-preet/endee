# 🚀 Endee RAG Chatbot - Complete Setup Guide

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that leverages **Endee** as a vector database for semantic search and intelligent question-answering.

---

## 📊 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACE                            │
│          (Modern Web UI with Real-time Chat)                │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP API
┌────────────────────▼────────────────────────────────────────┐
│                  FASTAPI BACKEND                             │
│  • Question Processing                                       │
│  • Embedding Generation (SentenceTransformers)              │
│  • Retrieval Orchestration                                  │
│  • LLM Integration (OpenAI or Local)                        │
└────────────────────┬────────────────────────────────────────┘
         ┌───────────┴──────────────┬────────────────────┐
         │                          │                    │
┌────────▼────────────┐  ┌─────────▼────────┐  ┌───────▼──────────┐
│  ENDEE VECTOR DB    │  │  LOCAL SEARCH    │  │  LLM SERVICE     │
│  • Semantic Search  │  │  (Fallback)      │  │  • GPT-4, etc.   │
│  • Top-K Retrieval  │  │                  │  │  • Auto-fallback │
│  • Scoring          │  │                  │  │                  │
└─────────────────────┘  └──────────────────┘  └──────────────────┘
         ▲                          ▲                    ▲
         └──────────────┬───────────┴────────────────────┘
                        │
              ┌─────────▼──────────┐
              │  VECTOR DATABASE   │
              │  (Document Store)  │
              │  • Embeddings      │
              │  • Metadata        │
              └────────────────────┘
```

---

## 🎯 Key Features

✅ **Semantic Search with Endee**
- Documents converted to embeddings
- Stored in Endee vector database
- Fast similarity-based retrieval

✅ **Fallback Architecture**
- Uses Endee when available
- Falls back to local TF-IDF similarity
- Graceful degradation

✅ **Multiple LLM Support**
- OpenAI integration (GPT-4, GPT-3.5)
- Local transformers (Flan-T5)
- Automatic fallback to retrieval-only mode

✅ **Modern UI**
- Real-time chat interface
- Live backend status monitoring
- Source attribution with scores
- Responsive design

---

## 🔧 Installation & Setup

### Prerequisites

- Python 3.9+
- Docker (optional, for Endee)
- pip or uv

### Step 1: Install Dependencies

```bash
cd rag-chatbot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Create `.env` file in `rag-chatbot/` directory:

```env
# Backend Configuration
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8000
LOG_LEVEL=INFO

# Embedding Model
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Endee Configuration
ENDEE_URL=http://127.0.0.1:8080
ENDEE_INDEX_NAME=rag_chatbot
ENDEE_SPACE_TYPE=cosine
ENDEE_PRECISION=float32
USE_ENDEE=true

# LLM Configuration (Optional)
# Option A: OpenAI
OPENAI_API_KEY=sk-***
LLM_MODEL=gpt-4o-mini

# Option B: Local Transformers
LOCAL_LLM_MODEL=google/flan-t5-small

# Retrieval
TOP_K=3
TEMPERATURE=0.2
```

### Step 3: Start Endee (if available)

```bash
# Using Docker
docker run -d -p 8080:8080 endeeio/endee:latest

# Or use your local Endee installation
# See: https://github.com/endee-io/endee
```

### Step 4: Run the Backend

```bash
# From rag-chatbot directory
python backend/app.py
```

You should see:
```
INFO:rag_chatbot:Using embedding backend: sentence-transformers:all-MiniLM-L6-v2
INFO:rag_chatbot:Using LLM backend: openai:gpt-4o-mini
INFO:rag_chatbot:Endee bootstrap status: ready
Uvicorn running on http://127.0.0.1:8000
```

### Step 5: Open the Frontend

```
http://127.0.0.1:8000
```

---

## 📝 How It Works

### 1️⃣ Document Embedding

Documents are converted to fixed-size embeddings:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents)  # → (N, 384) shape

# Stored in Endee
endee_client.insert_documents(documents, embeddings)
```

### 2️⃣ Query Processing

When you ask a question:

```
User Question
     ↓
Embed Question (same model)
     ↓
Search Endee for Top-K similar embeddings
     ↓
Retrieve Document Snippets
     ↓
Format Context
     ↓
Send to LLM with Context
     ↓
Generate Answer
```

### 3️⃣ Retrieval + LLM Pipeline

```python
def answer_question(question):
    # 1. Embed
    query_vector = embedding_model.encode(question)
    
    # 2. Retrieve (Endee or fallback)
    hits = endee_client.search(query_vector, top_k=3)
    context = format(hits)
    
    # 3. Generate
    answer = llm.generate(
        context=context,
        question=question
    )
    
    return answer
```

---

## 🗂️ Project Structure

```
rag-chatbot/
├── backend/
│   ├── app.py                 # Main FastAPI application
│   ├── endee_client.py        # Endee HTTP client
│   └── __init__.py
├── frontend/
│   └── index.html             # Web UI (React-style HTML)
├── data.txt                   # Knowledge base documents
├── requirements.txt           # Python dependencies
├── .env                       # Configuration file
├── .env.example               # Example configuration
├── docker-compose.yml         # Docker setup
└── README.md                  # This file
```

---

## 🔍 API Endpoints

### Get Backend Status

```bash
curl http://127.0.0.1:8000/api/health
```

Response:
```json
{
  "status": "ok",
  "documents_loaded": 24,
  "embedding_backend": "sentence-transformers:all-MiniLM-L6-v2",
  "endee_status": "ready",
  "llm_enabled": true,
  "llm_provider": "openai",
  "llm_model": "gpt-4o-mini"
}
```

### Chat Endpoint

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

Response:
```json
{
  "status": "success",
  "question": "What is RAG?",
  "answer": "Retrieval-Augmented Generation combines document retrieval with language model generation...",
  "retrieval_source": "endee",
  "llm_source": "openai",
  "endee_status": "ready",
  "sources": [
    {
      "id": "doc-1",
      "score": 0.8234,
      "text": "Retrieval-Augmented Generation (RAG)..."
    }
  ]
}
```

---

## 🎓 Understanding Endee Integration

### Why Endee?

**Traditional Search (TF-IDF):**
- Keyword matching only
- ❌ "What is semantic search?" doesn't match "embedding similarity"
- Slow with large datasets

**Endee Vector Search:**
- ✅ Semantic meaning matching
- ✅ "What is semantic search?" matches "embedding similarity"
- ✅ Sub-millisecond queries
- ✅ Hybrid search (vector + filters)

### How Embeddings Work

```
Document: "Neural networks are inspired by biology"
          ↓
Model (all-MiniLM-L6-v2)
          ↓
Vector: [-0.234, 0.891, -0.123, ..., 0.456]  (384 dimensions)
          ↓
Stored in Endee
```

### Similarity Scoring

```python
question = "How do neural networks work?"
q_vector = [-0.201, 0.867, -0.145, ..., 0.478]

# Cosine similarity
score = dot_product(q_vector, doc_vector) / (norm(q_vector) * norm(doc_vector))
# → 0.87 (very similar!)

# Endee returns top-3 matches sorted by score
```

---

## 🚨 Troubleshooting

### Issue: "Endee is offline"

**Cause:** Endee server not running

**Solution:**
```bash
# Start Endee
docker run -p 8080:8080 endeeio/endee:latest

# Or check if it's already running
curl http://127.0.0.1:8080/health
```

### Issue: "Embedding backend unavailable"

**Cause:** SentenceTransformers not installed or CUDA issues

**Solution:**
```bash
# Install/upgrade
pip install -U sentence-transformers

# Falls back to TF-IDF automatically
```

### Issue: "LLM returns empty response"

**Cause:** OpenAI API key invalid or rate limited

**Solution:**
```env
# Set valid key and check quota
OPENAI_API_KEY=sk-valid-key-here
```

### Issue: "Frontend won't load"

**Cause:** Backend not running or CORS issue

**Solution:**
```bash
# Start backend first
cd rag-chatbot
python backend/app.py

# Then open http://127.0.0.1:8000
```

---

## 📊 Performance Tips

### 1. **Optimize Embedding Model**

```env
# Fast (but less accurate)
EMBEDDING_MODEL=all-MiniLM-L6-v2

# More accurate (but slower)
EMBEDDING_MODEL=all-mpnet-base-v2
```

### 2. **Adjust Top-K**

```env
TOP_K=3    # Default: balance speed/quality
TOP_K=5    # More context
TOP_K=1    # Fastest
```

### 3. **Enable GPU**

```python
# Auto-detected by sentence-transformers
# Install CUDA: pip install torch torchvision torchaudio pytorch-cuda=12.1
```

### 4. **Cache Embeddings**

Built-in caching via @lru_cache decorator in app.py

---

## 🧪 Testing

### Test in Browser

1. Open http://127.0.0.1:8000
2. Type: "What is semantic search?"
3. Should see:
   - ✅ Backend: Online
   - ✅ Endee: Ready
   - ✅ Retrieved sources with scores
   - ✅ Answer with citations

### Test via CLI

```bash
# Python
python -c "
import requests
r = requests.post('http://127.0.0.1:8000/chat', 
                  json={'question': 'What is RAG?'})
print(r.json()['answer'])
"
```

---

## 🎁 New Features Added

### UI Enhancements
- ✨ Smooth animations and transitions
- 🎨 Gradient backgrounds and hover effects
- 📱 Fully responsive mobile design
- 🔄 Real-time status indicators
- 📊 Source attribution with scores

### Backend Improvements
- 🛡️ Graceful fallbacks
- 📈 Configurable parameters
- 🔍 Detailed logging
- ⚡ Performance optimized

---

## 📚 Resources

- **Endee Docs:** https://github.com/endee-io/endee
- **SentenceTransformers:** https://www.sbert.net
- **FastAPI:** https://fastapi.tiangolo.com
- **RAG Pattern:** https://arxiv.org/abs/2005.11401

---

## 🎯 Interview Talking Points

**Q: How did you use Endee?**

A: "I integrated Endee as the vector database layer for semantic search. Documents are embedded using SentenceTransformers and stored in Endee. During query time, user input is converted to an embedding and matched against stored vectors to retrieve the most relevant context. This enables efficient semantic similarity matching, which is the core of the RAG pipeline."

**Q: How does the RAG system work?**

A: "The system has three stages:
1. **Embedding:** Documents and queries are converted to semantic vectors
2. **Retrieval:** Endee performs fast similarity search to find top-K relevant documents
3. **Generation:** Retrieved context is fed to an LLM to generate grounded answers

This approach ensures answers are based on actual data rather than model hallucinations."

**Q: What's your fallback strategy?**

A: "If Endee is unavailable, the system falls back to local TF-IDF similarity search. If the LLM fails, we return just the retrieved documents. This ensures robustness and availability."

---

## 📝 License

MIT License - See LICENSE file

---

**Built with ❤️ using Endee, FastAPI, and SentenceTransformers**
