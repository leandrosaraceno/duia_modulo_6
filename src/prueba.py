import sys
from functools import partial
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .agente import Agente
from .clinical_notes_reader import ClinicalNotesReader
from .config import configurar_logs_consola
from .llm import LLM
from .modelo import ModeloDiabetes
from .rag.docs.retriever import retrieve_documents
from .recommendations import generar_recomendacion


# El índice clínico debe generarse previamente con:
# python -m src.rag.notas.ingest_clinical_notes
configurar_logs_consola()
llm = LLM()
historial = ClinicalNotesReader(llm=llm)

# 1. Entrenar el clasificador y crear el agente.
modelo = ModeloDiabetes("linear")
modelo.entrenar_modelo()
agente = Agente(
    modelo, historial,
    recuperar_guias=retrieve_documents,
    generar_recomendacion=partial(generar_recomendacion, llm=llm),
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
