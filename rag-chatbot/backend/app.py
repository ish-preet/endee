from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from backend.endee_client import EndeeClient, EndeeError, SearchHit
except ImportError:
    from endee_client import EndeeClient, EndeeError, SearchHit


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_INDEX = PROJECT_ROOT / 'frontend' / 'index.html'
DATA_FILE = PROJECT_ROOT / 'data.txt'

load_dotenv(PROJECT_ROOT / '.env')
load_dotenv(BASE_DIR / '.env')

logging.basicConfig(
    level=os.getenv('LOG_LEVEL', 'INFO').upper(),
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
)
logger = logging.getLogger('rag_chatbot')

DEFAULT_DOCS = [
    # RAG & Vector Database Concepts
    'Retrieval-Augmented Generation (RAG) combines retrieval and generation.',
    'RAG is useful because the model can answer from trusted notes instead of guessing.',
    'Endee is a vector database for semantic search, RAG, and hybrid retrieval.',
    'Endee stores embeddings and returns the most similar notes for a query.',
    'Embeddings are numeric representations of meaning.',
    'Semantic search finds related ideas even when the exact words are different.',
    'In this project, each note is embedded and inserted into Endee before search.',
    'The backend retrieves the top matching Endee notes and uses them as the answer context.',
    
    # Java & OOP
    'Java supports OOP concepts like inheritance, polymorphism, and encapsulation.',
    'Inheritance allows a class to inherit properties and methods from another class.',
    'Polymorphism is the ability of objects to take multiple forms or behaviors.',
    'Encapsulation is hiding internal details and exposing only necessary functionality.',
    'Java is a statically-typed, object-oriented programming language.',
    
    # Python & AI/ML
    'Python is widely used in artificial intelligence and machine learning.',
    'Python has excellent libraries for data science like NumPy, Pandas, and Scikit-learn.',
    'Python is interpreted, dynamically-typed, and beginner-friendly.',
    'Machine learning is a subset of artificial intelligence that allows systems to learn from data.',
    'Data science involves data analysis, visualization, and predictive modeling.',
    
    # Machine Learning & AI
    'Artificial intelligence (AI) encompasses systems that can perform tasks requiring intelligence.',
    'Machine learning models improve through experience and data without explicit programming.',
    'Supervised learning uses labeled data to train models for prediction.',
    'Unsupervised learning finds patterns in unlabeled data.',
    'Neural networks are inspired by biological neurons and used for deep learning.',
]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class EmbeddingBackend:
    name: str = 'embedding-backend'
    dimension: int = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class LlmBackend:
    name: str = 'llm-backend'
    provider: str = 'none'
    model_name: str = ''

    def generate(self, *, context: str, question: str, temperature: float) -> str:
        raise NotImplementedError


class OpenAILlmBackend(LlmBackend):
    provider = 'openai'

    def __init__(self, api_key: str, model_name: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
        self.name = f'openai:{model_name}'

    def generate(self, *, context: str, question: str, temperature: float) -> str:
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    'role': 'system',
                    'content': (
                        'You are a careful RAG assistant. Use the provided notes when they help, '
                        'but you may answer general concept questions from your own knowledge. '
                        'Answer in 1-3 short sentences and keep it clear and practical.'
                    ),
                },
                {
                    'role': 'user',
                    'content': f'Notes:\n{context}\n\nQuestion:\n{question}',
                },
            ],
            temperature=temperature,
        )
        content = completion.choices[0].message.content
        return content.strip() if content else ''


class LocalTransformersLlmBackend(LlmBackend):
    provider = 'local'

    def __init__(self, model_name: str) -> None:
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - import-time fallback
            raise RuntimeError('transformers backend is unavailable') from exc

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
        self.name = f'local-transformers:{model_name}'

    def generate(self, *, context: str, question: str, temperature: float) -> str:
        import torch

        prompt = (
            'You are a careful RAG assistant. Use the provided notes when they help, '
            'but you may answer general concept questions from your own knowledge. '
            'Answer in 1-3 short sentences and keep it clear and practical.\n\n'
            f'Notes:\n{context}\n\nQuestion:\n{question}\n\nAnswer:'
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=512,
        )
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                num_beams=2,
            )
        if outputs is None or len(outputs) == 0:
            return ''
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return str(text).strip()


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str) -> None:
        # Import lazily so the backend can fall back if the ML stack is broken.
        try:
            from sentence_transformers import SentenceTransformer as HFSentenceTransformer
        except Exception as exc:  # pragma: no cover - import-time fallback
            raise RuntimeError('sentence-transformers backend is unavailable') from exc

        self.model_name = model_name
        self.model = HFSentenceTransformer(model_name)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.name = f'sentence-transformers:{model_name}'

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class TfidfBackend(EmbeddingBackend):
    def __init__(self, texts: list[str]) -> None:
        self.vectorizer = TfidfVectorizer(stop_words='english')
        matrix = self.vectorizer.fit_transform(texts)
        self.dimension = int(matrix.shape[1])
        self.name = 'tfidf-fallback'

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts).astype(np.float32)
        vectors = matrix.toarray()
        vectors = normalize(vectors, norm='l2')
        return np.asarray(vectors, dtype=np.float32)


@dataclass(slots=True)
class DocumentStore:
    documents: list[dict[str, str]]
    vectors: np.ndarray
    lookup: dict[str, str]

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchHit]:
        if not self.documents:
            return []

        scores = self.vectors @ query_vector
        order = np.argsort(scores)[::-1][:top_k]
        hits: list[SearchHit] = []
        for index in order:
            doc = self.documents[int(index)]
            hits.append(
                SearchHit(
                    doc_id=doc['id'],
                    score=float(scores[int(index)]),
                    text=doc['text'],
                    raw={'source': 'local'},
                )
            )
        return hits


class RagService:
    def __init__(self) -> None:
        self.documents = load_documents()
        self.document_texts = [doc['text'] for doc in self.documents]
        self.embedding_backend = build_embedding_backend(self.document_texts)
        self.document_vectors = self.embedding_backend.encode(self.document_texts)
        self.store = DocumentStore(
            documents=self.documents,
            vectors=self.document_vectors,
            lookup={doc['id']: doc['text'] for doc in self.documents},
        )

        self.top_k = max(1, env_int('TOP_K', 3))
        self.temperature = env_float('TEMPERATURE', 0.2)
        self.llm_model = os.getenv('LLM_MODEL', 'gpt-4o-mini').strip() or 'gpt-4o-mini'
        self.local_llm_model = os.getenv('LOCAL_LLM_MODEL', 'google/flan-t5-small').strip() or 'google/flan-t5-small'
        self.llm_backend = build_llm_backend(self.llm_model, self.local_llm_model)
        self.use_endee = env_bool('USE_ENDEE', True)
        self.endee_space_type = os.getenv('ENDEE_SPACE_TYPE', 'cosine').strip() or 'cosine'
        self.endee_precision = os.getenv('ENDEE_PRECISION', 'float32').strip() or 'float32'
        self.endee_client = build_endee_client() if self.use_endee else None
        self.endee_status = 'disabled' if not self.endee_client else 'booting'
        if self.endee_client:
            self.endee_status = self._bootstrap_endee()

    def _bootstrap_endee(self) -> str:
        if not self.endee_client:
            return 'disabled'

        if not self.endee_client.health():
            logger.warning('Endee is not reachable. Falling back to local similarity search.')
            return 'offline'

        try:
            created = self.endee_client.ensure_index(
                self.embedding_backend.dimension,
                space_type=self.endee_space_type,
                precision=self.endee_precision,
            )
            self.endee_client.insert_documents(self.documents, self.document_vectors)
            return 'created' if created else 'ready'
        except Exception as exc:
            logger.warning('Endee bootstrap failed, using local fallback: %s', exc)
            return f'fallback: {exc}'

    def _ensure_endee_ready(self) -> bool:
        if not self.endee_client:
            return False
        if self.endee_status in {'ready', 'created'}:
            return True
        if not self.endee_client.health():
            self.endee_status = 'offline'
            return False
        try:
            created = self.endee_client.ensure_index(
                self.embedding_backend.dimension,
                space_type=self.endee_space_type,
                precision=self.endee_precision,
            )
            self.endee_client.insert_documents(self.documents, self.document_vectors)
            self.endee_status = 'created' if created else 'ready'
            return True
        except Exception as exc:
            logger.warning('Endee re-check failed, using local fallback: %s', exc)
            self.endee_status = f'fallback: {exc}'
            return False

    def _hydrate_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        for hit in hits:
            if not hit.text:
                hit.text = self.store.lookup.get(hit.doc_id, '')
        return hits

    def _format_context(self, hits: list[SearchHit]) -> str:
        if not hits:
            return 'No relevant context found.'

        parts: list[str] = []
        for rank, hit in enumerate(hits, start=1):
            parts.append(f'[{rank}] {hit.doc_id} | score={hit.score:.3f}\n{hit.text}')
        return '\n\n'.join(parts)

    @staticmethod
    def _compact_context(hits: list[SearchHit]) -> str:
        if not hits:
            return 'No relevant notes found.'

        return '\n'.join(f'- {hit.text}' for hit in hits[:3])

    @staticmethod
    def _normalize_question_for_llm(question: str) -> str:
        cleaned = question.strip()
        lowered = cleaned.lower().rstrip(' ?')
        if lowered.startswith('what is ') and ' and ' not in lowered:
            topic = cleaned[8:].strip().rstrip(' ?')
            if topic:
                return f'Explain {topic} in simple terms.'
        return cleaned

    @staticmethod
    def _fallback_answer(hits: list[SearchHit]) -> str:
        if not hits:
            return 'I could not find a relevant note in the knowledge base.'

        lines = ['I could not call the LLM, so here are the closest notes I found:']
        for hit in hits[:3]:
            lines.append(f'- {hit.text}')
        return '\n'.join(lines)

    def retrieve(self, question: str, top_k: int | None = None) -> tuple[list[SearchHit], str]:
        query_vector = self.embedding_backend.encode([question])[0]
        effective_top_k = top_k or self.top_k

        if self._ensure_endee_ready():
            try:
                hits = self.endee_client.search(query_vector, top_k=effective_top_k)  # type: ignore[union-attr]
                hits = self._hydrate_hits(hits)
                if hits:
                    return hits, 'endee'
            except EndeeError as exc:
                logger.warning('Endee search failed, using local fallback: %s', exc)
            except Exception as exc:
                logger.warning('Unexpected Endee error, using local fallback: %s', exc)

        hits = self.store.search(query_vector, effective_top_k)
        return self._hydrate_hits(hits), 'local'

    def answer_question(self, question: str) -> dict[str, Any]:
        hits, retrieval_source = self.retrieve(question)
        context = self._format_context(hits)
        llm_context = self._compact_context(hits)
        llm_question = self._normalize_question_for_llm(question)
        answer = self._fallback_answer(hits)
        llm_source = 'none'

        if self.llm_backend:
            try:
                # Always use retrieved context for LLM generation
                content = self.llm_backend.generate(
                    context=llm_context,
                    question=llm_question,
                    temperature=self.temperature,
                )
                if content and content.strip():
                    answer = content
                    llm_source = self.llm_backend.provider
                else:
                    # If LLM returns empty, fall back to retrieval-only
                    logger.warning('LLM returned empty response, using retrieval-only answer')
                    answer = self._fallback_answer(hits)
            except Exception as exc:
                logger.warning('LLM request failed, using retrieval-only answer: %s', exc)
                answer = self._fallback_answer(hits)

        return {
            'status': 'success' if llm_source != 'none' else 'retrieval_only',
            'question': question,
            'answer': answer,
            'context': context,
            'sources': [
                {
                    'id': hit.doc_id,
                    'score': round(float(hit.score), 4),
                    'text': hit.text,
                }
                for hit in hits
            ],
            'retrieval_source': retrieval_source,
            'llm_source': llm_source,
            'embedding_backend': self.embedding_backend.name,
            'endee_status': self.endee_status,
            'llm_enabled': self.llm_backend is not None,
            'llm_provider': self.llm_backend.provider if self.llm_backend else None,
            'llm_model': self.llm_backend.model_name if self.llm_backend else None,
            'openai_enabled': bool(self.llm_backend and self.llm_backend.provider == 'openai'),
            'openai_model': self.llm_backend.model_name if self.llm_backend and self.llm_backend.provider == 'openai' else None,
        }


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'on'}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)


def load_documents() -> list[dict[str, str]]:
    if DATA_FILE.exists():
        docs = [line.strip() for line in DATA_FILE.read_text(encoding='utf-8').splitlines() if line.strip()]
        if docs:
            return [{'id': f'doc-{index + 1}', 'text': text} for index, text in enumerate(docs)]
    return [{'id': f'doc-{index + 1}', 'text': text} for index, text in enumerate(DEFAULT_DOCS)]


def build_embedding_backend(texts: list[str]) -> EmbeddingBackend:
    model_name = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2').strip() or 'all-MiniLM-L6-v2'
    try:
        backend = SentenceTransformerBackend(model_name)
        logger.info('Using embedding backend: %s', backend.name)
        return backend
    except Exception as exc:
        logger.warning('SentenceTransformer backend unavailable (%s). Using TF-IDF fallback.', exc)
        backend = TfidfBackend(texts)
        logger.info('Using embedding backend: %s', backend.name)
        return backend


def build_llm_backend(openai_model: str, local_model: str) -> LlmBackend | None:
    api_key = os.getenv('OPENAI_API_KEY', '').strip()
    if api_key:
        try:
            backend = OpenAILlmBackend(api_key, openai_model)
            logger.info('Using LLM backend: %s', backend.name)
            return backend
        except Exception as exc:
            logger.warning('OpenAI backend unavailable (%s). Trying local fallback.', exc)

    try:
        backend = LocalTransformersLlmBackend(local_model)
        logger.info('Using LLM backend: %s', backend.name)
        return backend
    except Exception as exc:
        logger.warning('Local LLM backend unavailable (%s). Using retrieval-only fallback.', exc)
        return None


def build_endee_client() -> EndeeClient:
    return EndeeClient(
        base_url=os.getenv('ENDEE_URL', 'http://127.0.0.1:8080'),
        index_name=os.getenv('ENDEE_INDEX_NAME', 'rag_chatbot'),
        auth_token=os.getenv('ENDEE_AUTH_TOKEN', ''),
    )


app = FastAPI(title='Endee RAG Chatbot', version='1.0.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)


@lru_cache(maxsize=1)
def get_service() -> RagService:
    return RagService()


@app.on_event('startup')
def warm_up_service() -> None:
    get_service()


@app.get('/')
def serve_home() -> Any:
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {'status': 'ok', 'message': 'Frontend file not found.'}


@app.get('/api/health')
def health() -> dict[str, Any]:
    service = get_service()
    return {
        'status': 'ok',
        'documents_loaded': len(service.documents),
        'embedding_backend': service.embedding_backend.name,
        'endee_status': service.endee_status,
        'llm_enabled': service.llm_backend is not None,
        'llm_provider': service.llm_backend.provider if service.llm_backend else None,
        'llm_model': service.llm_backend.model_name if service.llm_backend else None,
        'openai_enabled': bool(service.llm_backend and service.llm_backend.provider == 'openai'),
        'openai_model': service.llm_backend.model_name if service.llm_backend and service.llm_backend.provider == 'openai' else None,
    }


@app.post('/chat')
def chat(request: ChatRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail='Question cannot be empty.')
    return get_service().answer_question(question)


if __name__ == '__main__':
    import uvicorn

    host = os.getenv('BACKEND_HOST', '127.0.0.1')
    port = env_int('BACKEND_PORT', 8000)
    uvicorn.run(app, host=host, port=port)
