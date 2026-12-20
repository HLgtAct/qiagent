from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .procedural_memory.embedding import DEFAULT_DIM, embed


@dataclass(frozen=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    start_line: int
    end_line: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}:{self.start_line}-{self.end_line}"


@dataclass(frozen=True)
class RetrievalHit:
    chunk: DocumentChunk
    score: float


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, text: str) -> Sequence[float]: ...


class DocumentRetriever(Protocol):
    name: str

    def search(
        self, query: str, *, top_k: int = 3, min_score: float = 0.2
    ) -> tuple[RetrievalHit, ...]: ...


class HashEmbedding:
    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.dim = dim
        self.name = f"feature-hash-{dim} (not semantic)"

    def embed(self, text: str) -> tuple[float, ...]:
        return embed(text, self.dim)


_BLOCKED_NAMES = frozenset({
    "credential", "credentials", "secret", "secrets", "token", "tokens",
    "password", "passwords", "private", "private_key", "private_keys",
    "id_rsa", "id_ed25519",
})


def load_documents(
    root: str | Path,
    paths: Iterable[str | Path],
    *,
    max_file_bytes: int = 1_000_000,
) -> tuple[Document, ...]:
    if max_file_bytes < 1:
        raise ValueError("max_file_bytes must be positive")
    base = Path(root).resolve(strict=True)
    if not base.is_dir():
        raise ValueError("document root must be a directory")
    documents: list[Document] = []
    seen: set[Path] = set()
    for raw in paths:
        requested = base / raw
        target = requested.resolve()
        if not target.is_relative_to(base):
            raise ValueError("document path escapes root")
        if not requested.is_relative_to(base):
            raise ValueError("document path escapes root")
        for relative in (requested.relative_to(base), target.relative_to(base)):
            if any(
                part.startswith(".") or Path(part).stem.lower() in _BLOCKED_NAMES
                for part in relative.parts
            ):
                raise ValueError("hidden or sensitive document path is not allowed")
        if target.suffix.lower() not in {".md", ".txt"}:
            raise ValueError("only Markdown and UTF-8 text documents are supported")
        if not target.is_file():
            raise ValueError("document must be an existing file")
        if target in seen:
            continue
        with target.open("rb") as stream:
            data = stream.read(max_file_bytes + 1)
        if len(data) > max_file_bytes:
            raise ValueError("document exceeds max_file_bytes")
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        documents.append(Document(target.relative_to(base).as_posix(), text))
        seen.add(target)
    return tuple(documents)


def split_document(
    document: Document, *, chunk_size: int = 800, overlap: int = 120
) -> tuple[DocumentChunk, ...]:
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError("require chunk_size > overlap >= 0")
    text = document.text
    line_starts = [0, *(index + 1 for index, char in enumerate(text) if char == "\n")]
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        snippet = text[start:end]
        if snippet.strip():
            chunks.append(DocumentChunk(
                chunk_id=f"{document.source}#chunk-{len(chunks) + 1}",
                source=document.source,
                start_line=bisect_right(line_starts, start),
                end_line=bisect_right(line_starts, end - 1),
                text=snippet,
            ))
        if end == len(text):
            break
        start = end - overlap
    return tuple(chunks)


def _unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("embedding must be a non-empty finite vector")
    norm = math.hypot(*vector)
    return tuple(value / norm for value in vector) if norm else vector


class InMemoryDocumentRetriever:
    def __init__(
        self,
        documents: Iterable[Document],
        *,
        embedding: EmbeddingProvider | None = None,
        chunk_size: int = 800,
        overlap: int = 120,
    ) -> None:
        if chunk_size < 1 or not 0 <= overlap < chunk_size:
            raise ValueError("require chunk_size > overlap >= 0")
        self.embedding = embedding or HashEmbedding()
        self.name = f"in-memory/{self.embedding.name}"
        self.chunks = tuple(
            chunk
            for document in documents
            for chunk in split_document(document, chunk_size=chunk_size, overlap=overlap)
        )
        self._vectors = tuple(
            _unit_vector(self.embedding.embed(chunk.text)) for chunk in self.chunks
        )
        if self._vectors and any(
            len(vector) != len(self._vectors[0]) for vector in self._vectors
        ):
            raise ValueError("document embeddings must share the same dimension")

    def search(
        self, query: str, *, top_k: int = 3, min_score: float = 0.2
    ) -> tuple[RetrievalHit, ...]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        if top_k < 1 or not 0 <= min_score <= 1:
            raise ValueError("require top_k >= 1 and 0 <= min_score <= 1")
        if not self.chunks:
            return ()
        vector = _unit_vector(self.embedding.embed(query))
        if len(vector) != len(self._vectors[0]):
            raise ValueError("query and document embeddings must share the same dimension")
        hits: list[RetrievalHit] = []
        for chunk, stored in zip(self.chunks, self._vectors):
            score = min(1.0, sum(left * right for left, right in zip(vector, stored)))
            if score > 0 and score >= min_score:
                hits.append(RetrievalHit(chunk, score))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return tuple(hits[:top_k])
