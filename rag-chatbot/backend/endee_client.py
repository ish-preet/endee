from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import quote

import msgpack
import requests


class EndeeError(RuntimeError):
    """Raised when the Endee HTTP API returns an error."""


@dataclass(slots=True)
class SearchHit:
    doc_id: str
    score: float
    text: str
    raw: dict[str, Any] | None = None


class EndeeClient:
    def __init__(
        self,
        base_url: str,
        index_name: str,
        auth_token: str = '',
        timeout_seconds: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip('/')
        self.index_name = index_name.strip()
        self.auth_token = auth_token.strip()
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.auth_token:
            headers['Authorization'] = self.auth_token
        if content_type:
            headers['Content-Type'] = content_type
        return headers

    def _url(self, suffix: str) -> str:
        return f'{self.base_url}{suffix}'

    def _request(
        self,
        method: str,
        suffix: str,
        *,
        json_body: Any | None = None,
        timeout_seconds: int | None = None,
    ) -> requests.Response:
        response = self.session.request(
            method,
            self._url(suffix),
            json=json_body,
            headers=self._headers('application/json' if json_body is not None else None),
            timeout=timeout_seconds or self.timeout_seconds,
        )
        if response.status_code >= 400:
            raise EndeeError(self._extract_error(response))
        return response

    @staticmethod
    def _extract_error(response: requests.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                if 'error' in payload:
                    return str(payload['error'])
                return str(payload)
        except Exception:
            pass
        text = response.text.strip()
        return text or f'Endee request failed with status {response.status_code}'

    @staticmethod
    def _decode_text(value: Any) -> str:
        if value is None:
            return ''
        if isinstance(value, str):
            return value
        if isinstance(value, bytes):
            return value.decode('utf-8', errors='replace')
        if isinstance(value, bytearray):
            return bytes(value).decode('utf-8', errors='replace')
        if isinstance(value, memoryview):
            return value.tobytes().decode('utf-8', errors='replace')
        if isinstance(value, list):
            try:
                return bytes(value).decode('utf-8', errors='replace')
            except Exception:
                return str(value)
        return str(value)

    def health(self) -> bool:
        try:
            self._request('GET', '/api/v1/health')
            return True
        except Exception:
            return False

    def list_indexes(self) -> list[dict[str, Any]]:
        payload = self._request('GET', '/api/v1/index/list').json()
        indexes = payload.get('indexes', []) if isinstance(payload, dict) else []
        return indexes if isinstance(indexes, list) else []

    def find_index(self) -> dict[str, Any] | None:
        for item in self.list_indexes():
            if item.get('name') == self.index_name:
                return item
        return None

    def get_index_info(self) -> dict[str, Any]:
        index_key = quote(self.index_name, safe='')
        payload = self._request('GET', f'/api/v1/index/{index_key}/info').json()
        return payload if isinstance(payload, dict) else {}

    def ensure_index(
        self,
        dimension: int,
        *,
        space_type: str = 'cosine',
        precision: str = 'float32',
    ) -> bool:
        existing = self.find_index()
        if existing is not None:
            existing_dimension = int(existing.get('dimension', dimension))
            if existing_dimension != dimension:
                raise EndeeError(
                    f'Existing Endee index "{self.index_name}" has dimension '
                    f'{existing_dimension}, expected {dimension}'
                )
            return False

        payload = {
            'index_name': self.index_name,
            'dim': int(dimension),
            'space_type': space_type,
            'precision': precision,
            'sparse_model': 'None',
        }
        self._request('POST', '/api/v1/index/create', json_body=payload)
        return True

    def insert_documents(
        self,
        documents: Sequence[dict[str, str]],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if len(documents) != len(vectors):
            raise EndeeError('Document and vector counts do not match')

        payload = []
        for doc, vector in zip(documents, vectors):
            payload.append(
                {
                    'id': doc['id'],
                    'vector': [float(value) for value in vector],
                    'meta': doc['text'],
                }
            )

        index_key = quote(self.index_name, safe='')
        self._request('POST', f'/api/v1/index/{index_key}/vector/insert', json_body=payload)

    def search(self, query_vector: Sequence[float], top_k: int = 3) -> list[SearchHit]:
        index_key = quote(self.index_name, safe='')
        response = self.session.post(
            self._url(f'/api/v1/index/{index_key}/search'),
            json={
                'vector': [float(value) for value in query_vector],
                'k': int(top_k),
                'include_vectors': False,
            },
            headers=self._headers('application/json'),
            timeout=self.timeout_seconds,
        )
        if response.status_code >= 400:
            raise EndeeError(self._extract_error(response))

        try:
            payload = msgpack.unpackb(response.content, raw=False)
        except Exception as exc:
            raise EndeeError(f'Failed to decode Endee response: {exc}') from exc

        if isinstance(payload, dict):
            items = payload.get('results', [])
            if not items and 'dense' in payload:
                items = payload.get('dense', [])
        elif isinstance(payload, list):
            items = payload
        else:
            items = []

        hits: list[SearchHit] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = self._decode_text(item.get('meta')).strip()
            hits.append(
                SearchHit(
                    doc_id=str(item.get('id', '')),
                    score=float(item.get('similarity', 0.0)),
                    text=text,
                    raw=item,
                )
            )
        return hits
