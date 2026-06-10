from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "google/flan-t5-small"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4
MAX_CONTEXT_CHARS = 6000
MAX_PDF_MB = 25

ALLOWED_EXTENSIONS = {".pdf"}
