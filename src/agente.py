from math import isfinite
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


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


class Estado(TypedDict, total=False):
    paciente_id: str
    formulario: dict
    faltantes: list[str]
    errores: list[str]
    prediccion: dict | None
    antecedentes: dict
    resumen: str


class Agente:
    def __init__(self, modelo, rag):
        self.modelo = modelo
        self.rag = rag
        grafo = StateGraph(Estado)
        grafo.add_node("validar", self.validar)
        grafo.add_node("predecir", self.predecir)
        grafo.add_node("consultar", self.consultar)
        grafo.add_node("reintentar", self.reintentar)
        grafo.add_node("resumir", self.resumir)

        grafo.add_edge(START, "validar")
        grafo.add_conditional_edges("validar", self.despues_de_validar,
                                    {"listo": "predecir", "pendiente": "consultar"})
        grafo.add_edge("predecir", "consultar")
        grafo.add_conditional_edges("consultar", self.despues_de_consultar,
                                    {"ampliar": "reintentar", "cerrar": "resumir"})
        grafo.add_edge("reintentar", "resumir")
        grafo.add_edge("resumir", END)
        self.grafo = grafo.compile()

    def ejecutar(self, paciente_id, formulario):
        if not isinstance(paciente_id, str) or not paciente_id.strip():
            raise ValueError("Seleccioná un paciente.")
        if not isinstance(formulario, dict):
            raise TypeError("El formulario debe ser un diccionario.")
        return self.grafo.invoke({"paciente_id": paciente_id.strip(),
                                  "formulario": formulario.copy(), "prediccion": None})

    def validar(self, estado):
        faltantes, errores = [], []
        for campo in self.modelo.variables:
            valor = estado["formulario"].get(campo)
            if valor is None or isinstance(valor, str) and not valor.strip():
                faltantes.append(campo)
            elif campo in self.modelo.numericas:
                try:
                    numero = float(valor)
                except (ValueError, TypeError, OverflowError):
                    numero = float("nan")
                if isinstance(valor, bool) or not isfinite(numero) or numero <= 0:
                    errores.append(f"{campo}: ingresá un número positivo y finito.")
            elif str(valor).strip().lower() not in {"sí", "si", "no"}:
                errores.append(f"{campo}: elegí sí o no.")
        return {"faltantes": faltantes, "errores": errores}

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
        return {"resumen": "\n".join(lineas)}
