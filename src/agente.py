import logging
from collections.abc import Callable
from math import isfinite
from os import getenv

from httpx import ReadTimeout
from ollama import Client
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger(__name__)


# Cada pregunta alternativa se usa a lo sumo una vez.
PREGUNTAS = {
    "antecedente_familiar_diabetes": (
        "¿Se documenta un antecedente familiar de diabetes?",
        "¿Se menciona diabetes en padres, hermanos u otros familiares del paciente?",
    ),
    "fumador_actual": (
        "¿Se documenta que el paciente fuma actualmente?",
        "¿Cuál es el último registro explícito de consumo actual o cese del tabaco del paciente?",
    ),
    "hipertension_previa": (
        "¿Se documenta un diagnóstico previo de hipertensión del paciente?",
        "¿Figura HTA personal entre los antecedentes médicos del paciente?",
    ),
}

PREGUNTA_GUIAS = (
    "¿Qué opciones de tratamiento inicial, farmacológico y no farmacológico, "
    "describen las guías para diabetes tipo 2 confirmada y qué se debe evaluar para elegirlas?"
)

TEMAS_MEDICIONES = {
    "glucosa": "evaluación y seguimiento de la glucemia",
    "a1c": "control con hemoglobina glucosilada (HbA1c)",
    "imc": "alimentación, actividad física y manejo del peso",
}

TEMAS_ANTECEDENTES = {
    "hipertension_previa": "hipertensión arterial y manejo del riesgo cardiovascular",
    "fumador_actual": "cesación tabáquica",
}


class FragmentoGuia(TypedDict):
    texto: str
    fuente: str
    pagina: int


class Estado(TypedDict, total=False):
    paciente_id: str
    formulario: dict
    faltantes: list[str]
    errores: list[str]
    campos_validos: list[str]
    prediccion: dict | None
    antecedentes: dict
    pregunta_guias: str
    guias: list[FragmentoGuia] | None
    error_sintesis: str
    sintesis_guias: str | None
    resumen: str


class Agente:
    
    def __init__(self, modelo, rag, *, recuperar_guias: Callable[[str], list[Document]] | None = None,):
        
        self.modelo = modelo
        self.rag = rag
        self.recuperar_guias = recuperar_guias
        grafo = StateGraph(Estado)
        grafo.add_node("validar", self.validar)
        grafo.add_node("predecir", self.predecir)
        grafo.add_node("consultar", self.consultar)
        grafo.add_node("reintentar", self.reintentar)
        grafo.add_node("consultar_guias", self.consultar_guias)
        grafo.add_node("sintetizar_guias", self.sintetizar_guias)
        grafo.add_node("resumir", self.resumir)

        grafo.add_edge(START, "validar")
        grafo.add_conditional_edges("validar", self.despues_de_validar,
                                    {"listo": "predecir", "pendiente": "consultar"})
        grafo.add_edge("predecir", "consultar")
        grafo.add_conditional_edges("consultar", self.despues_de_consultar,
                                    {"ampliar": "reintentar", "cerrar": "consultar_guias"})
        grafo.add_edge("reintentar", "consultar_guias")
        grafo.add_edge("consultar_guias", "sintetizar_guias")
        grafo.add_edge("sintetizar_guias", "resumir")
        grafo.add_edge("resumir", END)
        self.grafo = grafo.compile()

    def ejecutar(self, paciente_id, formulario):
        if not isinstance(paciente_id, str) or not paciente_id.strip():
            raise ValueError("Seleccioná un paciente.")
        if not isinstance(formulario, dict):
            raise TypeError("El formulario debe ser un diccionario.")
        return self.grafo.invoke({"paciente_id": paciente_id.strip(), "formulario": formulario.copy(), "prediccion": None})

    def validar(self, estado):
        faltantes, errores, campos_validos = [], [], []
        for campo in self.modelo.variables:
            valor = estado["formulario"].get(campo)
            if valor is None or isinstance(valor, str) and not valor.strip():
                faltantes.append(campo)
                continue
            if campo in self.modelo.numericas:
                try:
                    numero = float(valor)
                except (ValueError, TypeError, OverflowError):
                    numero = float("nan")
                if isinstance(valor, bool) or not isfinite(numero) or numero <= 0:
                    errores.append(f"{campo}: ingresá un número positivo y finito.")
                    continue
            elif str(valor).strip().lower() not in {"sí", "si", "no"}:
                errores.append(f"{campo}: elegí sí o no.")
                continue
            campos_validos.append(campo)
        return {"faltantes": faltantes, "errores": errores, "campos_validos": campos_validos}

    @staticmethod
    def despues_de_validar(estado):
        return "pendiente" if estado["faltantes"] or estado["errores"] else "listo"

    def predecir(self, estado):
        return {"prediccion": self.modelo.predecir(estado["formulario"])}

    def consultar(self, estado):
        antecedentes = {}
        for campo, (pregunta, _) in PREGUNTAS.items():
            antecedentes[campo] = self.rag.responder(estado["paciente_id"], pregunta)
        return {"antecedentes": antecedentes}

    @staticmethod
    def despues_de_consultar(estado):
        for lectura in estado["antecedentes"].values():
            if lectura["estado"] == "sin evidencia suficiente":
                return "ampliar"
        return "cerrar"

    def reintentar(self, estado):
        antecedentes = estado["antecedentes"].copy()
        for campo, lectura in antecedentes.items():
            if lectura["estado"] == "sin evidencia suficiente":
                alternativa = PREGUNTAS[campo][1]
                antecedentes[campo] = self.rag.responder(estado["paciente_id"], alternativa)
        return {"antecedentes": antecedentes}

    @staticmethod
    def pregunta_para_guias(estado: Estado) -> str:
        campos_validos = estado["campos_validos"]
        temas = [tema for campo, tema in TEMAS_MEDICIONES.items() if campo in campos_validos]
        for campo, tema in TEMAS_ANTECEDENTES.items():
            evidencia = estado["antecedentes"].get(campo, {}).get("estado")
            declarado = (
                campo in campos_validos
                and str(estado["formulario"][campo]).strip().lower() in {"sí", "si"}
            )
            if evidencia == "sí" or (evidencia == "sin evidencia suficiente" and declarado):
                temas.append(tema)

        if temas:
            return f"{PREGUNTA_GUIAS} Buscá referencias sobre {', '.join(temas)}."
        return PREGUNTA_GUIAS

    def consultar_guias(self, estado: Estado) -> Estado:
        if self.recuperar_guias is None:
            return {}
        pregunta = self.pregunta_para_guias(estado)
        try:
            guias = [
                {
                    "texto": doc.page_content,
                    "fuente": doc.metadata["source"],
                    "pagina": doc.metadata["page_number"],
                }
                for doc in self.recuperar_guias(pregunta)
            ]
        except Exception as exc:
            logger.warning("No se pudieron consultar las guías de referencia: %s", exc)
            logger.debug("Detalle del error al consultar las guías", exc_info=True)
            return {"pregunta_guias": pregunta, "guias": None}
        return {"pregunta_guias": pregunta, "guias": guias}

    
    def sintetizar_guias(self, estado: Estado) -> Estado:
        guias = estado.get("guias")
        if not guias:
            return {}
        pregunta = estado["pregunta_guias"]
        contexto = "\n\n".join(
            f"[{i}] {guia['fuente']} · p. {guia['pagina']}\n{guia['texto']}"
            for i, guia in enumerate(guias, start=1)
        )

        try:
            cliente = Client(host=getenv("RAG_OLLAMA_BASE_URL") or "http://127.0.0.1:11434", timeout=300)
            
            flujo = cliente.chat(
                stream=True,
                model=getenv("RAG_LLM_MODEL") or "qwen3:4b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Respondé en español usando exclusivamente los fragmentos "
                            "de las guías. Integrá la información relevante y citá cada "
                            "afirmación con el número de su fragmento, por ejemplo [2]. "
                            "Distinguí el tratamiento inicial de la intensificación posterior. "
                            "Si los fragmentos no alcanzan para responder algún punto, "
                            "indicalo. Presentá lo que dicen las guías sin formular "
                            "una indicación individual para el paciente."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Pregunta:\n{pregunta}\n\nFragmentos:\n{contexto}",
                    },
                ],
            )

            partes = []
            completo = False
            for bloque in flujo:
                partes.append(bloque.message.content or "")
                if bloque.done:
                    completo = True
                    break
            if not completo:
                return {"error_sintesis": "Ollama interrumpió la respuesta antes de completarla."}
            texto = "".join(partes).strip()
            if not texto:
                return {"error_sintesis": "Ollama terminó sin devolver texto."}
        except ReadTimeout:
            logger.warning("Ollama superó los 300 segundos de espera de lectura.")
            return {"error_sintesis": "Se agotó la espera de lectura de Ollama (300 segundos)."}
        except Exception:
            logger.exception("Falló la generación de la síntesis de guías")
            return {"sintesis_guias": None}
        return {"sintesis_guias": texto}

    def resumir(self, estado):
        lineas = [f"Preconsulta simulada de {estado['paciente_id']}", "", "Formulario"]
        for campo in self.modelo.variables:
            valor = estado["formulario"].get(campo)
            lineas.append(f"  {campo}: {'sin declarar' if campo in estado['faltantes'] else valor}")
        lineas.extend(["", "Resultado del clasificador académico"])
        pred = estado["prediccion"]
        if pred is None:
            lineas.append("Score pendiente.")
        else:
            lineas.append(f"Clase: {pred['clase']} | Score: {pred['score']}")
        lineas.extend(["", "Antecedentes documentados"])
        for campo, lectura in estado["antecedentes"].items():
            lineas.append(f"  {campo}: {lectura['estado']}")
            for cita in lectura["citas"]:
                if cita["paciente_id"] != estado["paciente_id"]:
                    raise ValueError("La cita corresponde a otro paciente.")
                lineas.append(f"    [{cita['nota_id']} · {cita['fecha']}] «{cita['cita_literal']}»")
        lineas.extend(["", "Campos faltantes: " + (", ".join(estado["faltantes"]) or "ninguno")])
        lineas.extend(estado["errores"])
        if "guias" in estado:
            lineas.extend(["", "Guías de referencia sobre tratamiento", estado["pregunta_guias"]])
            guias = estado["guias"]
            if guias:
                sintesis = estado.get("sintesis_guias")
                lineas.append(sintesis or estado.get("error_sintesis") or "Se recuperaron fragmentos, pero no se obtuvo una respuesta del LLM.")
                lineas.append("Fragmentos recuperados:")
                for i, guia in enumerate(guias, start=1):
                    lineas.append(f"  [{i}] {guia['fuente']} · p. {guia['pagina']}")
            elif guias is None:
                lineas.append("No se pudieron consultar las guías en esta preconsulta.")
            else:
                lineas.append("La consulta no devolvió fragmentos de las guías.")
        return {"resumen": "\n".join(lineas)}
