

import os
import json
import uuid
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Document model  (ref: LangChain Document, LlamaIndex TextNode)
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A chunk of text with metadata."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: Optional[np.ndarray] = None

    @property
    def id_hash(self) -> str:
        return hashlib.md5(self.text.encode()).hexdigest()[:8]

    def __repr__(self):
        return f"Document(id={self.doc_id[:8]}, chars={len(self.text)}, meta={self.metadata})"


# ---------------------------------------------------------------------------
# Text splitter  (ref: LangChain RecursiveCharacterTextSplitter)
# ---------------------------------------------------------------------------

class RecursiveTextSplitter:
    """
    Split text on a hierarchy of separators.
    Mirrors LangChain's RecursiveCharacterTextSplitter behaviour.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators    = separators or self.DEFAULT_SEPARATORS

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        sep = separators[0]
        next_seps = separators[1:]

        splits = text.split(sep) if sep else list(text)
        chunks: List[str] = []
        current = ""

        for s in splits:
            candidate = (current + sep + s).lstrip() if current else s
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(s) <= self.chunk_size:
                    current = s
                elif next_seps:
                    # Recurse with finer separator
                    chunks.extend(self._split(s, next_seps))
                    current = ""
                else:
                    # Hard split
                    for i in range(0, len(s), self.chunk_size - self.chunk_overlap):
                        chunks.append(s[i : i + self.chunk_size])
                    current = ""

        if current:
            chunks.append(current)

        # Merge small fragments with overlap
        return self._merge_with_overlap(chunks)

    def _merge_with_overlap(self, chunks: List[str]) -> List[str]:
        if not chunks:
            return []
        merged = [chunks[0]]
        for chunk in chunks[1:]:
            overlap = merged[-1][-self.chunk_overlap:] if self.chunk_overlap else ""
            candidate = overlap + chunk if overlap else chunk
            if len(candidate) <= self.chunk_size:
                merged[-1] = candidate
            else:
                merged.append(chunk)
        return merged

    def create_documents(
        self, texts: List[str], metadatas: Optional[List[dict]] = None
    ) -> List[Document]:
        metadatas = metadatas or [{} for _ in texts]
        docs: List[Document] = []
        for text, meta in zip(texts, metadatas):
            for i, chunk in enumerate(self.split_text(text)):
                docs.append(Document(text=chunk, metadata={**meta, "chunk_index": i}))
        return docs


# ---------------------------------------------------------------------------
# Embedding model  (ref: HuggingFace sentence-transformers)
# ---------------------------------------------------------------------------

class EmbeddingModel:
    """
    Wraps a sentence-transformers / HuggingFace embedding model.
    Falls back to a random projection if sentence-transformers is unavailable.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dim = 384  # default for MiniLM

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()
            logger.info(f"Loaded embedding model: {self.model_name} (dim={self._dim})")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Using random projection (NOT suitable for production)."
            )
            self._model = "random"

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    def embed(self, texts: List[str]) -> np.ndarray:
        self._load()
        if self._model == "random":
            rng = np.random.default_rng(42)
            return rng.standard_normal((len(texts), self._dim)).astype(np.float32)
        vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]


# ---------------------------------------------------------------------------
# Vector store  (Chroma-like interface, pure-Python / numpy backend)
# ---------------------------------------------------------------------------

class VectorStore:
    """
    In-process vector store with cosine similarity search.
    Mirrors Chroma's Collection API.
    ref: https://github.com/chroma-core/chroma
    """

    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir
        self._ids: List[str] = []
        self._embeddings: List[np.ndarray] = []
        self._documents: List[str] = []
        self._metadatas: List[dict] = []

        if persist_dir and os.path.exists(os.path.join(persist_dir, "store.json")):
            self._load()

    # -----------------------------------------------------------------------

    def add(
        self,
        documents: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
    ):
        metadatas = metadatas or [{} for _ in documents]
        ids = ids or [str(uuid.uuid4()) for _ in documents]

        self._ids.extend(ids)
        self._documents.extend(documents)
        self._metadatas.extend(metadatas)
        self._embeddings.extend([embeddings[i] for i in range(len(embeddings))])

        if self.persist_dir:
            self._save()

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return top-n most similar documents (cosine similarity)."""
        if not self._embeddings:
            return {"ids": [], "documents": [], "metadatas": [], "distances": []}

        matrix = np.stack(self._embeddings)          # (N, D)
        q = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        M = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
        scores = M @ q                                # (N,)

        # Metadata filtering
        mask = np.ones(len(scores), dtype=bool)
        if where:
            for k, v in where.items():
                mask &= np.array([m.get(k) == v for m in self._metadatas])

        scores[~mask] = -1.0
        top_idx = np.argsort(scores)[::-1][:n_results]
        top_idx = [i for i in top_idx if mask[i]]

        return {
            "ids":       [self._ids[i] for i in top_idx],
            "documents": [self._documents[i] for i in top_idx],
            "metadatas": [self._metadatas[i] for i in top_idx],
            "distances": [float(1.0 - scores[i]) for i in top_idx],
        }

    def count(self) -> int:
        return len(self._ids)

    def reset(self):
        self._ids.clear()
        self._embeddings.clear()
        self._documents.clear()
        self._metadatas.clear()
        if self.persist_dir:
            self._save()

    # Persistence ----------------------------------------------------------

    def _save(self):
        os.makedirs(self.persist_dir, exist_ok=True)
        state = {
            "ids": self._ids,
            "documents": self._documents,
            "metadatas": self._metadatas,
            "embeddings": [e.tolist() for e in self._embeddings],
        }
        with open(os.path.join(self.persist_dir, "store.json"), "w") as f:
            json.dump(state, f)

    def _load(self):
        with open(os.path.join(self.persist_dir, "store.json")) as f:
            state = json.load(f)
        self._ids       = state["ids"]
        self._documents = state["documents"]
        self._metadatas = state["metadatas"]
        self._embeddings = [np.array(e, dtype=np.float32) for e in state["embeddings"]]
        logger.info(f"Loaded vector store: {len(self._ids)} documents.")


# ---------------------------------------------------------------------------
# Document ingestion pipeline  (ref: LangChain, Haystack, PrivateGPT)
# ---------------------------------------------------------------------------

class DocumentIngestion:
    """
    Ingest raw files → split → embed → store.
    Supports: .txt, .md, .json, .pdf (requires pypdf).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        splitter: Optional[RecursiveTextSplitter] = None,
    ):
        self.store   = vector_store
        self.embedder = embedding_model
        self.splitter = splitter or RecursiveTextSplitter()

    def ingest_text(self, text: str, metadata: Optional[dict] = None) -> int:
        docs = self.splitter.create_documents([text], [metadata or {}])
        return self._add_docs(docs)

    def ingest_file(self, path: str) -> int:
        path = Path(path)
        suffix = path.suffix.lower()
        meta = {"source": str(path), "filename": path.name}

        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".json":
            data = json.loads(path.read_text())
            text = json.dumps(data, indent=2)
        elif suffix == ".pdf":
            text = self._extract_pdf(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        return self.ingest_text(text, meta)

    def ingest_directory(self, directory: str, glob: str = "**/*") -> int:
        total = 0
        for p in Path(directory).glob(glob):
            if p.is_file():
                try:
                    total += self.ingest_file(str(p))
                    logger.info(f"Ingested: {p}")
                except Exception as e:
                    logger.warning(f"Skipped {p}: {e}")
        return total

    def _add_docs(self, docs: List[Document]) -> int:
        texts = [d.text for d in docs]
        metas = [d.metadata for d in docs]
        ids   = [d.doc_id for d in docs]
        embs  = self.embedder.embed(texts)
        self.store.add(texts, embs, metas, ids)
        return len(docs)

    @staticmethod
    def _extract_pdf(path: Path) -> str:
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")


# ---------------------------------------------------------------------------
# Retriever  (ref: LangChain BaseRetriever, Haystack BM25Retriever)
# ---------------------------------------------------------------------------

@dataclass
class RetrievedContext:
    text: str
    score: float
    metadata: dict


class Retriever:
    """Dense retriever backed by VectorStore."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ):
        self.store    = vector_store
        self.embedder = embedding_model
        self.top_k    = top_k
        self.score_threshold = score_threshold

    def retrieve(self, query: str, where: Optional[dict] = None) -> List[RetrievedContext]:
        q_emb = self.embedder.embed_query(query)
        results = self.store.query(q_emb, n_results=self.top_k, where=where)
        contexts = []
        for doc, dist, meta in zip(
            results["documents"], results["distances"], results["metadatas"]
        ):
            score = 1.0 - dist
            if score >= self.score_threshold:
                contexts.append(RetrievedContext(text=doc, score=score, metadata=meta))
        return contexts


# ---------------------------------------------------------------------------
# RAG chain  (ref: LangChain RetrievalQA, LlamaIndex QueryEngine, PrivateGPT)
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information, say so honestly.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\nAnswer:"
)


class RAGChain:
    """
    Full RAG chain: retrieve → format prompt → generate.
    Compatible with any callable LLM backend (local NanoLLM or API).
    ref: LangChain RetrievalQA, LlamaIndex RetrieverQueryEngine
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: Callable[[str], str],
        prompt_template: str = RAG_SYSTEM_PROMPT,
        max_context_chunks: int = 5,
    ):
        self.retriever = retriever
        self.llm = llm
        self.prompt_template = prompt_template
        self.max_context_chunks = max_context_chunks

    def query(self, question: str, where: Optional[dict] = None) -> Dict[str, Any]:
        contexts = self.retriever.retrieve(question, where=where)[:self.max_context_chunks]

        context_str = "\n\n---\n\n".join(
            f"[Source: {c.metadata.get('source', 'unknown')} | score: {c.score:.2f}]\n{c.text}"
            for c in contexts
        )

        prompt = self.prompt_template.format(context=context_str, question=question)
        answer = self.llm(prompt)

        return {
            "answer": answer,
            "question": question,
            "source_documents": [
                {"text": c.text, "metadata": c.metadata, "score": c.score}
                for c in contexts
            ],
        }


# ---------------------------------------------------------------------------
# Convenience builder  (ref: PrivateGPT, Haystack Pipeline)
# ---------------------------------------------------------------------------

def build_rag_pipeline(
    persist_dir: str = "chroma_db",
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    llm: Optional[Callable[[str], str]] = None,
    top_k: int = 5,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple:
    """
    Build a ready-to-use RAG pipeline.
    Returns (ingestion, rag_chain).
    """
    embedder   = EmbeddingModel(embedding_model_name)
    store      = VectorStore(persist_dir=persist_dir)
    splitter   = RecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    ingestion  = DocumentIngestion(store, embedder, splitter)
    retriever  = Retriever(store, embedder, top_k=top_k)

    if llm is None:
        def llm(prompt: str) -> str:
            return f"[LLM not configured] Prompt: {prompt[:200]}…"

    chain = RAGChain(retriever, llm)
    return ingestion, chain
