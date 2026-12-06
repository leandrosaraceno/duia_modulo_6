import logging
from collections.abc import Callable
from math import isfinite
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger(__name__)


# Cada pregunta alternativa se usa a lo sumo una vez.
PREGUNTAS = {
    "diagnostico_previo_diabetes": (
        "¿Se documenta un diagnóstico previo de diabetes tipo 2 en el paciente?",
        "¿Alguna nota confirma un diagnóstico personal previo de diabetes tipo 2 o registra que el paciente lo niega?",
    ),
    "antecedente_familiar_diabetes": (
        "¿Se documenta un antecedente familiar de diabetes?",
        "¿Se menciona diabetes en padres, hermanos u otros familiares del paciente?",
    ),
    "fumador_actual": (
        "¿Se registra que el paciente haya fumado?",
        "¿Cuál es el último registro explícito de consumo actual o cese del tabaco del paciente?",
    ),
    "hipertension_previa": (
        "¿Se documenta un diagnóstico previo de hipertensión del paciente?",
        "¿Figura HTA personal entre los antecedentes médicos del paciente?",
    ),
}

ETIQUETAS_ANTECEDENTES = {
    "diagnostico_previo_diabetes": "Diagnóstico previo de diabetes tipo 2",
    "antecedente_familiar_diabetes": "Antecedente familiar de diabetes",
    "fumador_actual": "Fumador actual",
    "hipertension_previa": "Hipertensión previa",
}

CONSULTA_TRATAMIENTO = (
    "Tratamiento de la diabetes tipo 2 en adultos. Alimentación y actividad física, tratamiento "
    "farmacológico inicial, contraindicaciones y criterios para individualizar el tratamiento."
)
CONSULTA_PREVENCION = (
    "Prevención de diabetes tipo 2 en adultos con factores de riesgo. Alimentación saludable, "
    "actividad física y criterios para solicitar glucemia plasmática en ayunas para su detección."
)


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
    recomendacion: str
    resumen: str


class Agente:
    def __init__(
        self,
        modelo,
        rag,
        *,
        recuperar_guias: Callable[[str], list[Document]] | None = None,
        generar_recomendacion: Callable[[dict, list[FragmentoGuia]], str] | None = None,
    ):
        """Configura las dependencias y compila el grafo de preconsulta."""
        self.modelo = modelo
        self.rag = rag
        self.recuperar_guias = recuperar_guias
        self.generar_recomendacion = generar_recomendacion
        grafo = StateGraph(Estado)
        grafo.add_node("validar", self.validar)
        grafo.add_node("predecir", self.predecir)
        grafo.add_node("consultar", self.consultar)
        grafo.add_node("reintentar", self.reintentar)
        grafo.add_node("consultar_guias", self.consultar_guias)
        grafo.add_node("resumir", self.resumir)

        grafo.add_edge(START, "validar")
        grafo.add_conditional_edges("validar", self.despues_de_validar,
                                    {"listo": "predecir", "pendiente": "consultar"})
        grafo.add_edge("predecir", "consultar")
        grafo.add_conditional_edges("consultar", self.despues_de_consultar,
                                    {"ampliar": "reintentar", "cerrar": "consultar_guias"})
        grafo.add_edge("reintentar", "consultar_guias")
        grafo.add_edge("consultar_guias", "resumir")
        grafo.add_edge("resumir", END)
        self.grafo = grafo.compile()

    def ejecutar(self, paciente_id, formulario):
        """Ejecuta el grafo para el paciente indicado y devuelve su estado final."""
        if not isinstance(paciente_id, str) or not paciente_id.strip():
            raise ValueError("Seleccioná un paciente.")
        if not isinstance(formulario, dict):
            raise TypeError("El formulario debe ser un diccionario.")
        logger.info("Iniciando el procesamiento de la preconsulta.")
        resultado = self.grafo.invoke({"paciente_id": paciente_id.strip(),
                                      "formulario": formulario.copy(), "prediccion": None})
        logger.info("Procesamiento de la preconsulta finalizado.")
        return resultado

    def validar(self, estado):
        """Identifica los campos válidos, faltantes e inválidos del formulario."""
        logger.info("Validando el formulario.")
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
                etiqueta = ETIQUETAS_ANTECEDENTES.get(campo, campo)
                errores.append(f"{etiqueta}: elegí sí o no.")
                continue
            campos_validos.append(campo)
        logger.info("Validación del formulario finalizada.")
        return {"faltantes": faltantes, "errores": errores, "campos_validos": campos_validos}

    @staticmethod
    def despues_de_validar(estado):
        """Determina si el formulario permite ejecutar la predicción."""
        if estado["faltantes"] or estado["errores"]:
            logger.info("Predicción omitida porque hay campos faltantes o inválidos.")
            return "pendiente"
        return "listo"

    def predecir(self, estado):
        """Obtiene la clase y el puntaje del clasificador para el formulario."""
        logger.info("Prediciendo resultados con el modelo de machine learning.")
        prediccion = self.modelo.predecir(estado["formulario"])
        logger.info("Predicción del modelo finalizada.")
        return {"prediccion": prediccion}

    def consultar(self, estado):
        """Consulta las notas del paciente con la pregunta inicial de cada antecedente."""
        logger.info("Iniciando el RAG de antecedentes.")
        antecedentes = {}
        for campo, (pregunta, _) in PREGUNTAS.items():
            etiqueta = ETIQUETAS_ANTECEDENTES.get(campo, campo)
            logger.info("Consultando antecedente en las notas clínicas (%s).", etiqueta)
            antecedentes[campo] = self.rag.responder(estado["paciente_id"], pregunta)
        logger.info("Consulta inicial del RAG de antecedentes finalizada.")
        return {"antecedentes": antecedentes}

    @staticmethod
    def despues_de_consultar(estado):
        """Indica si algún antecedente requiere ampliar la búsqueda."""
        for lectura in estado["antecedentes"].values():
            if lectura["estado"] == "sin evidencia suficiente":
                return "ampliar"
        return "cerrar"

    def reintentar(self, estado):
        """Usa preguntas alternativas para los antecedentes sin evidencia suficiente."""
        logger.info("Ampliando la búsqueda del RAG de antecedentes por falta de evidencia.")
        antecedentes = estado["antecedentes"].copy()
        for campo, lectura in antecedentes.items():
            if lectura["estado"] == "sin evidencia suficiente":
                alternativa = PREGUNTAS[campo][1]
                etiqueta = ETIQUETAS_ANTECEDENTES.get(campo, campo)
                logger.info("Reintentando la consulta del antecedente (%s).", etiqueta)
                antecedentes[campo] = self.rag.responder(estado["paciente_id"], alternativa)
        logger.info("Búsqueda ampliada del RAG de antecedentes finalizada.")
        return {"antecedentes": antecedentes}

    def contexto_para_guias(self, estado: Estado) -> dict:
        """Prepara la predicción, los campos válidos y las citas del paciente para la recomendación."""
        formulario = {campo: estado["formulario"][campo] for campo in estado["campos_validos"]}
        antecedentes = {}
        for campo, lectura in estado["antecedentes"].items():
            evidencia = []
            for cita in lectura["citas"]:
                if cita["paciente_id"] != estado["paciente_id"]:
                    raise ValueError("La cita corresponde a otro paciente.")
                evidencia.append({"fecha": cita["fecha"], "texto": cita["cita_literal"]})
            antecedentes[campo] = {
                "estado": lectura["estado"] if evidencia else "sin evidencia suficiente",
                "evidencia": evidencia,
            }

        return {
            "prediccion": estado["prediccion"],
            "formulario": formulario,
            "condicion_de_medicion_de_glucosa": "ayuno desconocido",
            "campos_pendientes": [campo for campo in self.modelo.variables if campo not in formulario],
            "antecedentes": antecedentes,
        }

    def consultar_guias(self, estado: Estado) -> Estado:
        """Busca guías de prevención o tratamiento y genera una recomendación si hay fragmentos."""
        if self.recuperar_guias is None or self.generar_recomendacion is None:
            logger.info("Consulta de guías omitida porque el RAG de guías no está configurado.")
            return {}

        logger.info("Iniciando el RAG de guías clínicas.")
        contexto = self.contexto_para_guias(estado)
        diagnostico = contexto["antecedentes"]["diagnostico_previo_diabetes"]["estado"]
        consulta = CONSULTA_TRATAMIENTO if diagnostico == "sí" else CONSULTA_PREVENCION
        try:
            guias = [
                {"texto": doc.page_content, "fuente": doc.metadata["source"], "pagina": doc.metadata["page_number"]}
                for doc in self.recuperar_guias(consulta)
                if doc.page_content.strip()
            ]
        except Exception as exc:
            logger.warning("No se pudieron consultar las guías (%s).", type(exc).__name__)
            return {"recomendacion": ""}
        logger.info("Consulta del RAG de guías clínicas finalizada (%d fragmentos).", len(guias))
        if not guias:
            logger.info("Recomendación omitida porque no se recuperaron fragmentos de las guías.")
            return {"recomendacion": ""}

        logger.info("Generando la recomendación con las guías clínicas.")
        try:
            recomendacion = self.generar_recomendacion(contexto, guias)
        except Exception as exc:
            logger.warning("No se pudo generar la recomendación (%s).", type(exc).__name__)
            return {"recomendacion": ""}
        logger.info("Generación de la recomendación finalizada.")
        return {"recomendacion": recomendacion}

    @staticmethod
    def resumir_antecedentes(paciente_id, antecedentes, *, sintetizar=None):
        """Arma la síntesis de antecedentes con avisos y citas agrupadas por nota."""
        hallazgos = []
        avisos = []
        sin_evidencia = []
        notas = {}
        for campo, lectura in antecedentes.items():
            etiqueta = ETIQUETAS_ANTECEDENTES.get(campo, campo)
            if not lectura["citas"]:
                if lectura.get("historial_disponible", True):
                    sin_evidencia.append(etiqueta.lower())
                else:
                    aviso = lectura.get("detalle") or "El historial clínico no está disponible para esta consulta."
                    if aviso not in avisos:
                        avisos.append(aviso)
                continue

            evidencia = []
            for cita in lectura["citas"]:
                if cita["paciente_id"] != paciente_id:
                    raise ValueError("La cita corresponde a otro paciente.")
                pasaje = cita["cita_literal"]
                pasajes = notas.setdefault((cita["nota_id"], cita["fecha"]), [])
                if pasaje not in pasajes:
                    pasajes.append(pasaje)
                evidencia.append({"fecha": cita["fecha"], "texto": pasaje})
            hallazgos.append({"antecedente": etiqueta, "estado": lectura["estado"], "evidencia": evidencia})

        if sin_evidencia:
            avisos.append(f"Sin evidencia suficiente en las notas ({', '.join(sin_evidencia)}).")

        sintesis = ""
        if hallazgos and sintetizar is not None:
            logger.info("Generando la síntesis de antecedentes.")
            try:
                sintesis = sintetizar(hallazgos)
            except Exception as exc:
                logger.warning("No se pudo generar la síntesis de antecedentes (%s).", type(exc).__name__)
            else:
                logger.info("Generación de la síntesis de antecedentes finalizada.")
        if hallazgos and not sintesis:
            sintesis = " ".join(f"{item['antecedente']} ({item['estado']})." for item in hallazgos)

        lineas = ["", "Síntesis de antecedentes"]
        if sintesis:
            lineas.append(sintesis)
        lineas.extend(avisos)
        if not sintesis and not avisos:
            lineas.append("Sin antecedentes recuperados.")
        if notas:
            lineas.extend(["", "Notas utilizadas"])
            for (nota_id, fecha), pasajes in notas.items():
                lineas.append(f"  [{nota_id} · {fecha}]")
                lineas.extend(f"    «{pasaje}»" for pasaje in pasajes)
        return lineas

    def resumir(self, estado):
        """Reúne el formulario, la predicción, los antecedentes y la recomendación en un resumen."""
        logger.info("Armando el resumen de la preconsulta.")
        lineas = [f"Preconsulta simulada de {estado['paciente_id']}", "", "Formulario"]
        for campo in self.modelo.variables:
            etiqueta = ETIQUETAS_ANTECEDENTES.get(campo, campo)
            valor = estado["formulario"].get(campo)
            lineas.append(f"  {etiqueta}: {'sin declarar' if campo in estado['faltantes'] else valor}")
        lineas.extend(["", "Resultado del clasificador académico"])
        pred = estado["prediccion"]
        if pred is None:
            lineas.append("Score pendiente.")
        else:
            lineas.append(f"Clase: {pred['clase']} | Score: {pred['score']}")
        lineas.extend(self.resumir_antecedentes(
            estado["paciente_id"],
            estado["antecedentes"],
            sintetizar=getattr(self.rag, "sintetizar_antecedentes", None),
        ))
        etiquetas_faltantes = [ETIQUETAS_ANTECEDENTES.get(campo, campo) for campo in estado["faltantes"]]
        lineas.extend(["", "Campos faltantes: " + (", ".join(etiquetas_faltantes) or "ninguno")])
        lineas.extend(estado["errores"])
        if "recomendacion" in estado:
            lineas.extend([
                "", "Recomendación para conversar con tu equipo de salud",
                estado["recomendacion"] or "No hay una recomendación respaldada por las guías para mostrar.",
            ])
        resumen = "\n".join(lineas)
        logger.info("Resumen de la preconsulta finalizado.")
        return {"resumen": resumen}
