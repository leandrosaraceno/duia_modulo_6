from agente import Agente
from modelo import ModeloDiabetes
from rag.docs.recommendations import generar_recomendacion
from rag.docs.retriever import retrieve_documents
from rag.notas.clinical_rag import ClinicalRAG


# El índice clínico debe generarse previamente con:
# python -m src.rag.notas.ingest_clinical_notes
rag = ClinicalRAG()

# 1. Entrenar el clasificador y crear el agente.
modelo = ModeloDiabetes("linear")
modelo.entrenar_modelo()
agente = Agente(
    modelo, rag,
    recuperar_guias=retrieve_documents,
    generar_recomendacion=generar_recomendacion,
)

# 2. Ejecutar la preconsulta usando una nota del corpus persistente.
formulario = {
    "edad": 52,
    "imc": 28.4,
    "glucosa": 112,
    "a1c": 5.9,
    "antecedente_familiar_diabetes": "sí",
    "fumador_actual": "no",
    "hipertension_previa": "sí",
}

resultado = agente.ejecutar("PAT-001", formulario)
print(resultado["resumen"])
