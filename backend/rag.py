from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    GENERATION_MODEL_NAME,
    MAX_CONTEXT_CHARS,
    METADATA_PATH,
    TOP_K,
)
from backend.pdf_utils import extract_text_from_pdf, infer_document_title, split_text_into_chunks


@dataclass
class ChunkRecord:
    id: int
    document_name: str
    document_title: str
    source_path: str
    chunk_index: int
    text: str


class RAGEngine:
    def __init__(self) -> None:
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._generator = None
        self._generator_error: Optional[str] = None
        self._lock = threading.Lock()

        self.index = self._load_index()
        self.records: List[ChunkRecord] = self._load_metadata()
        self._next_id = (max((r.id for r in self.records), default=-1) + 1)

    def _load_index(self):
        if FAISS_INDEX_PATH.exists():
            return faiss.read_index(str(FAISS_INDEX_PATH))
        return faiss.IndexFlatIP(self.embedding_model.get_sentence_embedding_dimension())

    def _load_metadata(self) -> List[ChunkRecord]:
        if not METADATA_PATH.exists():
            return []
        with METADATA_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        records: List[ChunkRecord] = []
        for item in raw:
            item = dict(item)
            item.setdefault("document_title", item.get("document_name", ""))
            records.append(ChunkRecord(**item))
        return records

    def _save_state(self) -> None:
        FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        with METADATA_PATH.open("w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in self.records], f, ensure_ascii=False, indent=2)

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def add_document(self, pdf_path: str, document_name: str) -> Dict[str, Any]:
        text = extract_text_from_pdf(pdf_path)
        if not text.strip():
            return {"added": 0, "chunks": 0, "message": "No se pudo extraer texto del PDF."}

        document_title = infer_document_title(text, document_name)
        chunks = split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        if not chunks:
            return {"added": 0, "chunks": 0, "message": "El PDF no generó fragmentos indexables."}

        embeddings = self._embed_texts(chunks)

        with self._lock:
            self.index.add(embeddings)
            for idx, chunk in enumerate(chunks):
                self.records.append(
                    ChunkRecord(
                        id=self._next_id,
                        document_name=document_name,
                        document_title=document_title,
                        source_path=str(Path(pdf_path).resolve()),
                        chunk_index=idx,
                        text=chunk,
                    )
                )
                self._next_id += 1
            self._save_state()

        return {
            "added": len(chunks),
            "chunks": len(chunks),
            "document_title": document_title,
            "message": "Documento indexado correctamente.",
        }

    def search(self, query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
        if not self.records:
            return []

        query_vec = self._embed_texts([query])
        scores, indices = self.index.search(query_vec, min(top_k, len(self.records)))

        results: List[Dict[str, Any]] = []
        seen_docs = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            record = self.records[idx]
            dedupe_key = (record.document_name, record.chunk_index)
            if dedupe_key in seen_docs:
                continue
            seen_docs.add(dedupe_key)
            results.append(
                {
                    "score": float(score),
                    "document_name": record.document_name,
                    "document_title": record.document_title,
                    "chunk_index": record.chunk_index,
                    "text": record.text,
                    "id": record.id,
                }
            )
        return results

    def _load_generator(self):
        if self._generator is not None or self._generator_error is not None:
            return self._generator

        try:
            from transformers import pipeline

            self._generator = pipeline(
                task="text2text-generation",
                model=GENERATION_MODEL_NAME,
            )
        except Exception as exc:  # pragma: no cover - fallback path
            self._generator_error = str(exc)
            self._generator = None

        return self._generator

    def build_context(self, results: List[Dict[str, Any]], max_chars: int = MAX_CONTEXT_CHARS) -> str:
        context_parts: List[str] = []
        total = 0
        for item in results:
            snippet = item["text"].strip()
            block = f"[Documento: {item['document_title'] or item['document_name']} | Fragmento {item['chunk_index']}]\n{snippet}"
            if total + len(block) > max_chars:
                remaining = max_chars - total
                if remaining <= 0:
                    break
                block = block[:remaining]
            context_parts.append(block)
            total += len(block)
            if total >= max_chars:
                break
        return "\n\n---\n\n".join(context_parts)

    def _is_title_question(self, question: str) -> bool:
        normalized = question.lower().strip()
        patterns = [
            r"\bt[ií]tulo\b",
            r"\bnombre del documento\b",
            r"\bcomo se llama\b",
            r"\bc[uú]al es el documento\b",
            r"\bqu[eé] documento es\b",
        ]
        return any(re.search(pattern, normalized) for pattern in patterns)

    def _clean_answer(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return cleaned

        markers = ["Contexto:", "Pregunta:", "Respuesta:", "Answer:"]
        for marker in markers:
            if marker in cleaned:
                cleaned = cleaned.split(marker, 1)[-1].strip()

        cleaned = re.sub(r"^#+\s*", "", cleaned).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _format_title_answer(self, results: List[Dict[str, Any]]) -> str:
        if not results:
            return "No hay documentos indexados todavía."
        best = results[0]
        title = best.get("document_title") or best.get("document_name") or "Documento sin título"
        return f"El documento se llama: {title}"

    def answer(self, question: str, top_k: int = TOP_K) -> Dict[str, Any]:
        results = self.search(question, top_k=top_k)
        context = self.build_context(results)

        if not context:
            return {
                "answer": "Todavía no hay documentos indexados. Sube un PDF primero.",
                "context": "",
                "sources": [],
                "generator": "none",
            }

        if self._is_title_question(question):
            return {
                "answer": self._format_title_answer(results),
                "context": context,
                "sources": results,
                "generator": "title_heuristic",
            }

        prompt = (
            "Eres un asistente de preguntas y respuestas sobre documentos. "
            "Responde en español, de forma breve y directa, usando solo el contexto. "
            "Si la respuesta no aparece en el contexto, di exactamente: 'No encuentro esa información en el documento.'\n\n"
            f"Contexto:\n{context}\n\n"
            f"Pregunta: {question}\n"
            "Respuesta breve y final:"
        )

        generator = self._load_generator()
        if generator is None:
            fallback = results[0]["text"][:320] if results else "No hay contexto disponible."
            return {
                "answer": (
                    "No pude cargar el modelo de lenguaje local. "
                    "Fragmento más relevante encontrado:\n\n"
                    f"{fallback}"
                ),
                "context": context,
                "sources": results,
                "generator": self._generator_error or "unavailable",
            }

        try:
            output = generator(
                prompt,
                max_new_tokens=96,
                do_sample=False,
                num_beams=2,
                repetition_penalty=1.12,
                truncation=True,
            )
            raw_answer = output[0].get("generated_text", "") if output else ""
            answer = self._clean_answer(raw_answer)
            if not answer:
                answer = "No pude generar una respuesta útil con el modelo local."
        except Exception as exc:  # pragma: no cover - fallback path
            answer = f"No se pudo generar una respuesta con el modelo local: {exc}"

        return {
            "answer": answer,
            "context": context,
            "sources": results,
            "generator": GENERATION_MODEL_NAME,
        }

    def stats(self) -> Dict[str, Any]:
        docs = {r.document_name for r in self.records}
        return {
            "documents": len(docs),
            "chunks": len(self.records),
            "index_ready": bool(self.records),
        }
