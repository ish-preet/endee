# ⚡ Quick Start - Get Running in 2 Minutes

## 🎯 Minimal Setup

### Step 1: Install Dependencies
```bash
cd rag-chatbot
pip install -r requirements.txt
```

### Step 2: Start Backend
```bash
python backend/app.py
```

### Step 3: Open Browser
```
http://127.0.0.1:8000
```

Done! ✅

---

## 🔥 With Endee (Recommended)

### Prerequisites
- Docker or Endee server running on `localhost:8080`

### Start Endee
```bash
# Docker
docker run -d -p 8080:8080 endeeio/endee:latest

# Or native - see https://github.com/endee-io/endee
```

### Create .env
```env
USE_ENDEE=true
ENDEE_URL=http://127.0.0.1:8080
ENDEE_INDEX_NAME=rag_chatbot
```

### Start Backend
```bash
python backend/app.py
```

### Open UI
```
http://127.0.0.1:8000
```

---

## 🤖 With OpenAI LLM (Optional)

```env
OPENAI_API_KEY=sk-your-key
LLM_MODEL=gpt-4o-mini
```

Backend will auto-detect and use it!

---

## 📊 Status Checks

**Health Endpoint:**
```bash
curl http://127.0.0.1:8000/api/health
```

**Chat Endpoint:**
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

---

## 🛠️ Customization

| Setting | Default | Purpose |
|---------|---------|---------|
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Embedding generator |
| `TOP_K` | 3 | Documents retrieved per query |
| `TEMPERATURE` | 0.2 | LLM creativity (0=precise, 1=creative) |
| `ENDEE_SPACE_TYPE` | cosine | Similarity metric |

---

## ✅ What You Should See

✅ Backend logs:
```
INFO:rag_chatbot:Using embedding backend: sentence-transformers:all-MiniLM-L6-v2
INFO:rag_chatbot:Endee bootstrap status: ready
Uvicorn running on http://127.0.0.1:8000
```

✅ UI shows:
- Backend: ✅ Online
- Endee: ⚡ Ready
- LLM: 🤖 Available

✅ Try a question:
```
You: What is RAG?

Bot: [Answer with sources] 
📚 Retrieved Sources (3)
#1 doc-1 (0.923)
#2 doc-3 (0.891)  
#3 doc-5 (0.867)
```

---

## 🚨 Common Issues

**Backend won't start?**
```bash
# Check port
netstat -tlnp | grep 8000

# Use different port
BACKEND_PORT=8001 python backend/app.py
```

**Endee offline?**
```bash
# Check if running
curl http://127.0.0.1:8080/health

# Start it
docker run -p 8080:8080 endeeio/endee:latest
```

**LLM not working?**
- Remove `OPENAI_API_KEY` → falls back to local (slower but free)
- Or check key is valid

---

## 📚 Full Guide

See `README_DEPLOYMENT.md` for comprehensive documentation.

---

**Ready? Start typing! 🚀**
