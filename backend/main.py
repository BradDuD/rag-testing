from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import ALLOWED_EXTENSIONS, MAX_PDF_MB, UPLOAD_DIR
from backend.rag import RAGEngine

app = FastAPI(title="rag-app", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

engine = RAGEngine()

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


class QuestionRequest(BaseModel):
    question: str
    top_k: int | None = None


@app.get("/")
def home():
    index_file = frontend_dir / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_file))


@app.get("/health")
def health():
    return {"status": "ok", **engine.stats()}


@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    filename = Path(file.filename or "document.pdf").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Solo se permiten archivos PDF.")

    temp_path = UPLOAD_DIR / filename
    size = 0
    with temp_path.open("wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_PDF_MB * 1024 * 1024:
                buffer.close()
                temp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"El PDF supera {MAX_PDF_MB} MB.")
            buffer.write(chunk)

    result = engine.add_document(str(temp_path), filename)
    return {"filename": filename, **result, **engine.stats()}


@app.post("/ask")
def ask(request: QuestionRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    top_k = request.top_k or 4
    return engine.answer(question, top_k=top_k)


@app.get("/documents")
def documents():
    return {"stats": engine.stats(), "documents": [r.__dict__ for r in engine.records]}
