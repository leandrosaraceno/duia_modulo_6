# Preconsulta de diabetes tipo 2

La aplicación de preconsulta combina dos fuentes RAG independientes.

- La aplicación hace una búsqueda en las guías clínicas en PDF y usa los fragmentos, el formulario, el resultado del clasificador y los antecedentes en un solo prompt. La recomendación para el paciente indica el PDF y la página consultada.
- Las notas clínicas sintéticas se recuperan por `patient_id` y aportan citas para responder las preguntas sobre antecedentes.

## Preparar el entorno

Desde la raíz del proyecto, con Python 3.12 y Ollama instalados, creá el entorno con `python3.12 -m venv .venv` si todavía no existe.

```bash
.venv/bin/python -m pip install -r src/rag/requirements.txt Flask pandas scikit-learn langgraph
```

Si Ollama todavía no está en ejecución, abrilo o ejecutá `ollama serve` en otra terminal.

## 1. Generar los índices RAG

La indexación se ejecuta antes de levantar el servidor. No se generan embeddings durante una consulta HTTP.

### Guías clínicas

Con los PDFs en `datos/docs_rag/`, descargá el modelo de embeddings y ejecutá la ingesta:

```bash
ollama pull bge-m3
.venv/bin/python -m src.rag.docs.ingest_documents
```

El índice se guarda en `datos/chroma_docs/`.

### Notas clínicas

Las notas de [synthetic_clinical_notes.json](datos/notas/synthetic_clinical_notes.json) se indexan completas: cada nota es un documento, sin chunking. El índice se guarda en `datos/chroma_notas/`, en la colección `clinical_notes`.

```bash
.venv/bin/python -m src.rag.notas.ingest_clinical_notes
```

La ingesta es persistente e idempotente: si el corpus no cambió, no vuelve a calcular los embeddings. Si se modifica el archivo de notas, hay que ejecutar nuevamente este comando antes de consultar las nuevas notas.

Para cambiar las rutas, la colección o la configuración de Ollama, podés usar un `.env` en la raíz con las variables de [la plantilla](src/rag/.env.example).

## 2. Estructura del RAG

Los componentes están separados por tipo de fuente:

- `src/rag/docs/`: ingesta, almacenamiento y recuperación de guías clínicas.
- `src/rag/notas/`: validación, ingesta, recuperación y generación de respuestas para notas.
- [clinical_rag.py](src/rag/notas/clinical_rag.py): consulta el índice de notas ya construido; no crea ni actualiza el índice.

El servidor carga ambos recuperadores al iniciar. Si el índice de notas no existe, la aplicación continúa disponible, pero las respuestas de antecedentes quedan en `sin evidencia suficiente` hasta ejecutar la ingesta.

Las notas ingresadas desde el formulario se guardan en `datos/preconsultas/`. Actualmente se almacenan como evidencia de la preconsulta, pero no se agregan automáticamente al índice durante la consulta. La sincronización incremental de esas nuevas notas queda como próximo paso.

## 3. Levantar el servidor

Descargá `qwen3:4b` con `ollama pull qwen3:4b` para consultar las notas y generar las recomendaciones a partir de las guías.

```bash
.venv/bin/python src/server.py
```

Abrí [http://127.0.0.1:5000](http://127.0.0.1:5000). Si el puerto está ocupado, podés elegir otro con `.venv/bin/python src/server.py --port 5001`.

## 4. Verificar la instalación

Para ejecutar las pruebas de carga y validación del dataset de notas:

```bash
.venv/bin/python -m unittest src.rag.notas.test_clinical_notes
```

Para probar la recuperación de guías clínicas:

```bash
.venv/bin/python -m unittest src.rag.docs.test_retrieval
```
