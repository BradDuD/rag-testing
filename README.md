# rag-app

Proyecto educativo de RAG (Retrieval-Augmented Generation) en local.

## Qué hace
- Sube PDFs simples.
- Extrae texto.
- Divide el contenido en chunks.
- Genera embeddings con Hugging Face (`sentence-transformers`).
- Guarda y consulta similitud con FAISS.
- Responde preguntas usando un modelo open source local (`google/flan-t5-small` por defecto).

## Mejoras incluidas
- Respuesta directa para preguntas de título/nombre del documento.
- Contexto más limpio para el modelo generativo.
- Postprocesado básico de la salida para evitar que se repita el prompt.

## Estructura
```text
rag-app/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── rag.py
│   └── pdf_utils.py
├── frontend/
│   └── index.html
├── data/
├── config.py
├── tests/
└── requirements.txt
```

## Instalación
```bash
pip install -r requirements.txt
```

## Ejecutar
```bash
uvicorn backend.main:app --reload
```

Luego abre:
```text
http://127.0.0.1:8000/
```

## Pruebas
```bash
python -m unittest discover -s tests
```

## Notas
- Funciona mejor con PDFs con texto real, no escaneados.
- Si el modelo de generación no se descarga o no está disponible, el backend devuelve un fallback con el fragmento más relevante.
