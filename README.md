# Preconsulta de diabetes tipo 2

## Preparar el entorno

Desde la raíz del proyecto, con Python 3.12 y Ollama instalados, creá el entorno con `python3.12 -m venv .venv` si todavía no existe.

```bash
.venv/bin/python -m pip install -r src/rag/requirements.txt Flask pandas scikit-learn langgraph
```

Si Ollama todavía no está en ejecución, abrilo o ejecutá `ollama serve` en otra terminal.

## 1. Generar el índice del RAG

Con los PDFs en `datos/docs_rag/`, descargá el modelo de embeddings y ejecutá la ingesta.

```bash
ollama pull bge-m3
.venv/bin/python -m src.rag.ingest_documents
```

El índice se guarda en `datos/chroma_db/`. Para cambiar las rutas o la configuración de Ollama, podés usar un `.env` en la raíz con las variables de [la plantilla](src/rag/.env.example).

## 2. Levantar el servidor

Si vas a cargar notas clínicas, descargá también `qwen3:4b` con `ollama pull qwen3:4b`.

```bash
.venv/bin/python src/server.py
```

Abrí [http://127.0.0.1:5000](http://127.0.0.1:5000). Si el puerto está ocupado, podés elegir otro con `.venv/bin/python src/server.py --port 5001`.
