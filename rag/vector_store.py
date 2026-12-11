"""
Vector Store Manager using ChromaDB and Sentence Transformers.
Supports indexing PDFs, semantic similarity search, deletion, and re-indexing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL
from rag.pdf_processor import PDFProcessor


class VectorStoreManager:
    """Manages ChromaDB collection with SentenceTransformer embeddings."""

    COLLECTION_NAME = "campus_policies"

    def __init__(self, persist_dir: Path = CHROMA_PERSIST_DIR, model_name: str = EMBEDDING_MODEL):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.processor = PDFProcessor()
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._ef = self._load_embedding_function()
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_embedding_function(self):
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.model_name
        )

    def index_pdf(self, file_path: Path, filename: str) -> Dict[str, Any]:
        """Extract, chunk, embed, and upsert a PDF into ChromaDB."""
        chunks, meta = self.processor.process_pdf(file_path, filename)
        doc_id = meta["doc_id"]

        # Remove existing chunks for this doc_id before re-indexing
        self.delete_document(doc_id)

        ids = [f"{doc_id}_p{c.metadata['page_number']}_c{c.metadata['chunk_index']}" for c in chunks]
        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        self._collection.add(ids=ids, documents=texts, metadatas=metadatas)
        return meta

    def delete_document(self, doc_id: str):
        """Delete all chunks belonging to doc_id from ChromaDB."""
        self._collection.delete(where={"doc_id": doc_id})

    def reindex_all(self, doc_records: List[Dict[str, Any]]) -> int:
        """Clear collection and re-index all existing uploaded PDFs."""
        missing = [rec["file_path"] for rec in doc_records if not Path(rec["file_path"]).is_file()]
        if missing:
            raise FileNotFoundError(
                "Cannot re-index; source PDFs are missing: " + ", ".join(missing)
            )
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        indexed_count = 0
        for rec in doc_records:
            p = Path(rec["file_path"])
            if p.exists():
                self.index_pdf(p, rec["filename"])
                indexed_count += 1
        return indexed_count

    def search(self, query: str, top_k: int = 6, category_hint: Optional[str] = None) -> List[Dict[str, Any]]:
        """Semantic similarity search returning passages with citations and scores."""
        count = self._collection.count()
        if count == 0:
            return []

        search_query = f"{category_hint}: {query}" if category_hint and category_hint != "Other" else query
        n = min(max(top_k * 4, top_k), count)
        query_options = {
            "query_texts": [search_query],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
        if category_hint and category_hint != "Other":
            filtered = self._collection.query(
                **query_options,
                where={"category": category_hint},
            )
            # Older indexes may not have category metadata; retain compatibility.
            results = filtered if filtered.get("documents", [[]])[0] else self._collection.query(**query_options)
        else:
            results = self._collection.query(**query_options)

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for text, meta, dist in zip(docs, metas, dists):
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            passage = {
                "text": text,
                "document_name": meta.get("document_name", "Unknown"),
                "page_number": meta.get("page_number", 1),
                "section": meta.get("section", "General"),
                "doc_date": meta.get("doc_date", ""),
                "doc_id": meta.get("doc_id", ""),
                "category": meta.get("category", "Other"),
                "similarity": similarity,
            }
            grouped.setdefault(passage["doc_id"] or passage["document_name"], []).append(passage)

        # Spread retrieval across source documents so a relevant circular is not
        # hidden by multiple nearly identical chunks from one handbook.
        passages = []
        source_groups = list(grouped.values())
        for chunk_index in range(2):
            for source_passages in source_groups:
                if chunk_index < len(source_passages):
                    passages.append(source_passages[chunk_index])
                    if len(passages) >= top_k:
                        return passages
        return passages

    def total_chunks(self) -> int:
        return self._collection.count()
