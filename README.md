# Preconsulta de diabetes tipo 2

Prototipo académico de preconsulta con historias clínicas sintéticas. El agente valida el formulario, consulta un clasificador para estimar un puntaje y usa dos índices RAG. Las notas aportan antecedentes y citas del paciente. Las guías clínicas aportan fragmentos para generar una recomendación con su PDF y página de referencia.

## 1. Clonar e instalar

Necesitás Git, Python 3.12, Ollama y conexión a internet para la instalación inicial. Los comandos usan una terminal Bash o Zsh. Ejecutalos desde la raíz del repositorio después de clonarlo.

```bash
git clone https://github.com/leandrosaraceno/duia_modulo_6.git
cd duia_modulo_6
python3.12 -m venv .venv
.venv/bin/python -m pip install -r src/rag/requirements.txt Flask pandas scikit-learn langgraph
```

En una terminal aparte, iniciá Ollama con `ollama serve` si el servicio todavía no está corriendo. Dejalo activo durante la indexación, la preconsulta y el benchmark. Volvé a la terminal del proyecto y descargá los modelos.

```bash
ollama pull bge-m3
ollama pull qwen3:4b
```

La configuración predeterminada usa Ollama en `http://127.0.0.1:11434`. Si necesitás cambiar la URL, los modelos o las rutas de los datos, copiá `.env.example` a `.env` y editá los valores antes de indexar. [Plantilla de configuración](.env.example)

## 2. Generar los índices e iniciar el servidor

El repositorio incluye los datos para la primera ejecución. Generá los índices de Chroma antes de arrancar Flask. [PDF de las guías](datos/docs_rag/) · [Notas sintéticas](datos/notas/synthetic_clinical_notes.json) · [CSV del clasificador](datos/diabetes.csv)

```bash
.venv/bin/python -m src.rag.docs.ingest_documents
.venv/bin/python -m src.rag.notas.ingest_clinical_notes
```

Verificá que los comandos informen `Fragmentos indexados` y `Documentos clínicos indexados` con cantidades mayores que cero. Los índices se guardan en `datos/chroma_docs/` y `datos/chroma_notas/`. Si cambia algún corpus, repetí su ingesta y reiniciá el servidor. La ingesta reutiliza los embeddings del corpus cuando sigue siendo el mismo.

El evaluador busca `benchmark/` y el repositorio guarda sus casos en `Benchmark/`. Antes de arrancar Flask en una copia limpia, este bloque crea un alias en los sistemas de archivos que distinguen mayúsculas y minúsculas.

```bash
if [ ! -d benchmark ]; then
  ln -s Benchmark benchmark
fi
```

Iniciá Flask y esperá a que la terminal muestre la dirección del servidor. Al arrancar, entrena y evalúa el clasificador con el CSV incluido.

```bash
.venv/bin/python -m src.server --modelo linear
```

Abrí [http://127.0.0.1:5000](http://127.0.0.1:5000). Si el puerto está ocupado, agregá `--port 5001` al comando y usá ese puerto en el navegador.

## 3. Ejecutar el primer caso

En la pestaña **Preconsulta**, completá el formulario con los datos sintéticos del caso `C01`. [Casos del agente](Benchmark/casos.json)

| Campo | Valor |
| --- | --- |
| ID del paciente | `PAT-001` |
| Fecha de preconsulta | `2025-08-01` |
| Edad | 70 años |
| IMC | 20,6 kg/m² |
| Glucosa | 100 mg/dL |
| HbA1c | 8 % |
| Antecedente familiar de diabetes | Sí |
| Fumador actual | Sí |
| Hipertensión previa | Sí |

Hacé clic en **Enviar datos** y esperá el mensaje **Preconsulta procesada.** La primera solicitud puede tardar varios minutos según el equipo. Comprobá que aparezcan la clase **Positivo (1)** y el puntaje del clasificador, `Campos faltantes: ninguno`, citas con ID y fecha en **Notas utilizadas** y una referencia a PDF y página en la recomendación. La redacción generada puede variar entre ejecuciones.

## 4. Ejecutar el benchmark desde la interfaz

1. Con Flask y Ollama activos, abrí la pestaña **Evaluación del sistema**.
2. En **Benchmark académico**, hacé clic en **Ejecutar benchmark completo** y confirmá la ejecución de los casos simulados.
3. Dejá la página abierta mientras se muestra el tiempo transcurrido. Al terminar, el panel se actualiza automáticamente y muestra **Último benchmark completo disponible** junto con las métricas del clasificador, el agente, la recuperación RAG y la generación.

Para repetir la validación, volvé a usar **Ejecutar benchmark completo**. **Actualizar resultados** carga el último informe guardado. Con el clasificador `linear`, el informe se guarda en `Benchmark/resultados_integrados_linear_todo.json`.

## 5. Resultados de validación

La corrida registrada en el benchmark integrado usó regresión logística (`linear`), `qwen3:4b` para generación y `bge-m3` para embeddings. [Informe completo del benchmark](Benchmark/resultados_integrados_linear_todo.json)

### Clasificador ML

El clasificador se entrenó con 2.800 registros y se evaluó con 1.200. La partición fue estratificada por clase, con una proporción de 70/30 y semilla 42.

| Métrica en el conjunto de prueba | Resultado |
| --- | ---: |
| Accuracy | 75,08 % |
| Precisión de la clase positiva | 69,52 % |
| Recall (sensibilidad) | 60,79 % |
| Especificidad | 83,78 % |
| F1-score | 64,86 % |
| ROC-AUC | 82,76 % |

La matriz de confusión registró 625 verdaderos negativos, 121 falsos positivos, 178 falsos negativos y 276 verdaderos positivos.

### Agente

El benchmark ejecutó los 10 casos sintéticos previstos. Las comprobaciones incluyen el manejo de campos faltantes o inválidos, cuándo ejecutar la predicción, los estados y las citas de antecedentes, y la elección de la consulta de guías. [Casos del agente](Benchmark/casos.json)

| Métrica | Resultado | Criterio |
| --- | ---: | --- |
| TSR automático | 40,00 % (4 de 10 casos) | Casos que pasaron todas sus verificaciones |
| Cumplimiento | 92,64 % (151 de 163 verificaciones) | Verificaciones individuales que pasaron |

De las 12 verificaciones fallidas, 10 correspondieron a estados de antecedentes y 2 a la elección de la consulta de guías. En `C01`, por ejemplo, el lector devolvió `sin evidencia suficiente` para tabaquismo actual y el caso esperaba `no`.

#### Recuperación RAG y generación

El RAG clínico procesó 20 consultas, 18 con referencias etiquetadas. El documental procesó 3 consultas, todas con referencias. La ejecución terminó con 0 errores de recuperación. Las métricas se promedian sobre las consultas con referencias y `k` indica la cantidad de resultados solicitados. El recall mide qué proporción de las referencias etiquetadas se recuperó.

| k | Precision@k clínico | Recall@k clínico | MRR@k clínico | Precision@k documental | Recall@k documental | MRR@k documental |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,8889 | 0,7222 | 0,8889 | 0,3333 | 0,1667 | 0,3333 |
| 3 | 0,4444 | 1,0000 | 0,9444 | 0,3333 | 0,8333 | 0,6111 |
| 4 | 0,3333 | 1,0000 | 0,9444 | 0,2500 | 0,8333 | 0,6111 |
| 5 | 0,2667 | 1,0000 | 0,9444 | 0,2000 | 0,8333 | 0,6111 |
| 10 | 0,1333 | 1,0000 | 0,9444 | 0,1000 | 0,8333 | 0,6111 |

El lector acertó 26 de los 36 estados de antecedentes esperados (72,22 %). Las 54 respuestas del LLM respetaron el formato de su esquema (100 %). La revisión semántica de esta corrida figura pendiente.

| Tarea del LLM | Respuestas válidas / llamadas | Tiempo medio |
| --- | ---: | ---: |
| Lectura de notas | 37/37 | 18,59 s |
| Recomendación | 9/9 | 161,50 s |
| Síntesis de antecedentes | 8/8 | 16,14 s |

## Componentes del proyecto

- Servidor Flask con la interfaz web y la API local. [`src/server.py`](src/server.py)
- Ingesta y recuperación de fragmentos de las guías. [`src/rag/docs/`](src/rag/docs/)
- Ingesta de notas completas y recuperación por paciente. [`src/rag/notas/`](src/rag/notas/)
- Lector de antecedentes con validación de citas y síntesis de notas. [`src/clinical_notes_reader.py`](src/clinical_notes_reader.py)
- Generación de recomendaciones con las guías y el contexto del agente. [`src/recommendations.py`](src/recommendations.py)
- Cliente de generación estructurada con Ollama. [`src/llm.py`](src/llm.py)
