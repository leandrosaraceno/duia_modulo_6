from pathlib import Path

from agente import Agente
from modelo import ModeloDiabetes
from rag.retriever import retrieve_documents
from rag_clinico import RAG, Nota


# 1. Preparar una nota de ejemplo la primera vez que se ejecuta el script.
carpeta_datos = Path(__file__).resolve().parent.parent / "datos"
carpeta = carpeta_datos / "historias_clinicas"
carpeta.mkdir(exist_ok=True)

archivo = carpeta / "P001_demo_N001.txt"

if not archivo.exists():
    archivo.write_text(
        "El paciente refiere que su madre tiene diabetes tipo 2. "
        "Niega consumo actual de tabaco. "
        "Consta diagnóstico previo de hipertensión arterial.",
        encoding="utf-8",
    )

# 2. Indexar la nota con su paciente, identificador y fecha.
rag = RAG(
    directorio_indice=carpeta_datos / "indice_rag",
    embed="bge-m3:latest",
    llm="qwen3:4b",
)

nota = Nota(
    paciente_id="P001",
    nota_id="N001",
    fecha="2026-11-20",
    archivo=archivo,
)
rag.indexar([nota])

# 3. Entrenar el clasificador y crear el agente.
modelo = ModeloDiabetes("linear")
modelo.entrenar_modelo()
agente = Agente(modelo=modelo, rag=rag, recuperar_guias=retrieve_documents)

# 4. Ejecutar la preconsulta.
formulario = {
    "edad": 52,
    "imc": 28.4,
    "glucosa": 112,
    "a1c": 5.9,
    "antecedente_familiar_diabetes": "sí",
    "fumador_actual": "no",
    "hipertension_previa": "sí",
}

resultado = agente.ejecutar("P001", formulario)
print(resultado["resumen"])
