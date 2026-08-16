from __future__ import annotations

import hashlib
import io
import os
import shutil
from pathlib import Path
from typing import Any

import chromadb
import cohere
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from docx import Document


class HRRAGEngine:
    """Document ingestion + Chroma retrieval + Cohere grounded answering."""

    def __init__(
        self,
        db_path: str | Path,
        collection_name: str,
        chat_model: str,
        embedding_model: str,
    ):
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def _api_key(self) -> str:
        key = os.getenv("COHERE_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "COHERE_API_KEY is not configured. Copy .env.example to .env and add your Cohere API key."
            )
        return key

    def _client(self):
        return cohere.ClientV2(api_key=self._api_key())

    def _embedding_fn(self):
        return embedding_functions.CohereEmbeddingFunction(
            api_key=self._api_key(),
            model_name=self.embedding_model,
        )

    def _client_db(self):
        self.db_path.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(self.db_path))

    def collection(self):
        return self._client_db().get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn(),
        )

    def count(self) -> int:
        try:
            return self.collection().count()
        except Exception:
            return 0

    @staticmethod
    def _read_pdf(data: bytes) -> list[dict[str, Any]]:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page_no, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": page_no, "text": text})
        return pages

    @staticmethod
    def _read_docx(data: bytes) -> list[dict[str, Any]]:
        doc = Document(io.BytesIO(data))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        # DOCX has no reliable page model without a rendering engine, so treat
        # the document as one logical page for source attribution.
        return [{"page": 1, "text": "\n".join(paragraphs)}] if paragraphs else []

    @staticmethod
    def _chunk(text: str, size: int = 1000, overlap: int = 160) -> list[str]:
        if overlap >= size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        chunks = []
        step = size - overlap
        for start in range(0, len(text), step):
            chunk = text[start:start + size].strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def _records(self, pages, source_name: str):
        records = []
        for page_info in pages:
            for idx, chunk in enumerate(self._chunk(page_info["text"])):
                records.append({
                    "id": hashlib.sha1(
                        f"{source_name}|{page_info['page']}|{idx}|{chunk}".encode()
                    ).hexdigest(),
                    "document": chunk,
                    "metadata": {
                        "source": source_name,
                        "page": page_info["page"],
                        "chunk_index": idx,
                    },
                })
        return records

    def ingest(self, uploaded_files, existing_hashes: dict[str, str]) -> dict[str, Any]:
        collection = self.collection()
        added_files, skipped_files, indexed_hashes = [], [], {}
        records = []
        pages_total = 0

        for uploaded in uploaded_files:
            data = uploaded.getvalue()
            file_hash = hashlib.sha1(data).hexdigest()
            if file_hash in existing_hashes:
                skipped_files.append(uploaded.name)
                continue

            suffix = Path(uploaded.name).suffix.lower()
            if suffix == ".pdf":
                pages = self._read_pdf(data)
            elif suffix == ".docx":
                pages = self._read_docx(data)
            else:
                continue

            file_records = self._records(pages, uploaded.name)
            records.extend(file_records)
            pages_total += len(pages)
            added_files.append(uploaded.name)
            indexed_hashes[file_hash] = uploaded.name

        if records:
            collection.upsert(
                ids=[r["id"] for r in records],
                documents=[r["document"] for r in records],
                metadatas=[r["metadata"] for r in records],
            )

        return {
            "added_files": added_files,
            "skipped_files": skipped_files,
            "indexed_hashes": indexed_hashes,
            "pages": pages_total,
            "chunks": len(records),
            "total": collection.count(),
        }

    def reset(self):
        db = self._client_db()
        try:
            db.delete_collection(self.collection_name)
        except Exception:
            pass

    @staticmethod
    def _context(chunks):
        return "\n\n".join(
            f"Source {i}: {x['metadata'].get('source','unknown')}, "
            f"page {x['metadata'].get('page','?')}\n{x['document']}"
            for i, x in enumerate(chunks, 1)
        )

    def ask(self, question: str, top_k: int = 5):
        collection = self.collection()
        result = collection.query(query_texts=[question], n_results=top_k)

        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        chunks = []
        for doc, meta, distance in zip(docs, metas, distances):
            chunks.append({
                "document": doc,
                "metadata": meta or {},
                "distance": distance,
            })

        if not chunks:
            return (
                "I could not find relevant information in the indexed HR policies.",
                [],
            )

        context = self._context(chunks)
        system = (
            "You are the HR AI Agent for a college AI & ML department. "
            "Answer employee questions using ONLY the supplied HR policy context. "
            "Do not invent policy, eligibility, dates, benefits, approvals, or exceptions. "
            "If the policy context does not contain the answer, clearly say that the "
            "information is not available in the uploaded HR documents and recommend "
            "contacting the HR department. Keep the answer professional and concise. "
            "Where possible, cite the source document and page."
        )
        prompt = (
            f"Employee question:\n{question}\n\n"
            f"HR policy context:\n{context}\n\n"
            "Provide the best policy-grounded answer."
        )

        response = self._client().chat(
            model=self.chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )

        parts = []
        for item in getattr(response.message, "content", []) or []:
            if getattr(item, "type", None) == "text":
                parts.append(item.text)
        answer = "\n".join(parts).strip() or "No answer was returned."

        sources = []
        for c in chunks:
            m = c["metadata"]
            sources.append({
                "source": m.get("source", "unknown"),
                "page": m.get("page", "?"),
                "chunk_index": m.get("chunk_index", "?"),
                "preview": c["document"][:240].replace("\n", " "),
            })
        return answer, sources
