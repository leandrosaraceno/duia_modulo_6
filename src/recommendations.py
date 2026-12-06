"""Redacta una recomendación de preconsulta a partir de las guías."""

import json
import re
from collections.abc import Mapping, Sequence
from contextlib import closing, nullcontext

from pydantic import BaseModel, Field

from .llm import LLM


class Recomendacion(BaseModel):
    fuente: int = Field(ge=1, description="ID del fragmento que respalda la recomendación.")
    opcion: str = Field(min_length=12, max_length=280, pattern=r"^[^¿?]+$")
    motivo: str = Field(min_length=12, max_length=700)
    proximo_paso: str = Field(min_length=12, max_length=280)


PROMPT_RECOMENDACION = (
    "Redactá un mensaje de unas 60 a 100 palabras para que la paciente sepa qué hablar con su "
    "equipo de salud. Hablale de vos y usá palabras cotidianas, como «azúcar en sangre».\n"
    "Elegí una medida que figure en un fragmento y devolvé su ID en fuente. En opcion, "
    "escribí una oración completa con una acción para conversar, como «Consultá si te "
    "conviene revisar tu alimentación y actividad física con el equipo». En motivo, explicá "
    "qué podría aportar la medida y conectala con un antecedente o dato simple del caso. "
    "En proximo_paso, sugerí qué llevar o qué preguntar en la consulta para avanzar.\n"
    "Con un diagnóstico personal de diabetes documentado, orientá el mensaje al manejo "
    "de esa condición. En los demás casos, orientalo a prevención o evaluación. "
    "Usá las mediciones y la predicción académica para elegir el tema, sin volcarlas en la "
    "respuesta ni interpretarlas. Evitá clasificar resultados, afirmar diagnósticos o incluir "
    "puntos de corte, edades mínimas, plazos, horas de ayuno y dosis. Presentá los hábitos como parte del cuidado. "
    "Reservá cualquier decisión de iniciar, suspender o cambiar medicación para el equipo.\n"
    "Ejemplo de tono para evaluación, si la guía lo respalda: «Conversá con tu equipo de salud "
    "sobre si conviene hacer un análisis de azúcar en sangre. Como hay diabetes en tu familia, "
    "ese control puede ayudar a decidir si necesitás seguimiento. Si tenés estudios previos, "
    "llevalos y preguntá cómo prepararte en caso de que te indiquen otro análisis». "
    "Adaptá la sugerencia al caso y al fragmento real. Respondé en JSON con fuente, opcion, "
    "motivo y proximo_paso."
)

DETALLES_PARA_LA_CONSULTA = re.compile(
    r"\b(?:mg\s*/\s*dl|mmol\s*/\s*l|score|imc|prediabetes|sin (?:medicamentos|medicaci[oó]n|f[aá]rmacos))\b"
    r"|\d\s*(?:%|(?:horas?|semanas?|meses?)\b)",
    re.IGNORECASE,
)

MOTIVOS_DOCUMENTADOS = {
    "diagnostico_previo_diabetes": (
        "En tus notas figura un diagnóstico de diabetes tipo 2. Podés revisar con el equipo "
        "cómo incorporar esta medida a tu cuidado."
    ),
    "antecedente_familiar_diabetes": (
        "En tus notas figura que hay diabetes en tu familia. Ese antecedente le sirve a tu "
        "equipo para decidir qué cuidados y controles tienen sentido para vos."
    ),
}


def parte_para_la_paciente(parte: str) -> str:
    """Filtra las oraciones con detalles técnicos reservados para la consulta."""
    oraciones = re.split(r"(?<=[.!?])\s+", " ".join(parte.split()))
    return " ".join(oracion for oracion in oraciones if not DETALLES_PARA_LA_CONSULTA.search(oracion))


def generar_recomendacion(
    contexto: dict,
    guias: Sequence[Mapping[str, object]],
    *,
    llm: LLM | None = None,
) -> str:
    """Redacta una recomendación con el contexto de la preconsulta y cita la guía usada."""
    fragmentos = [
        {"id": indice, "texto": guia["texto"]}
        for indice, guia in enumerate(guias, start=1)
    ]
    datos = json.dumps({"preconsulta": contexto, "guias": fragmentos}, ensure_ascii=False)
    entrada = (
        "Leé los datos del caso y los fragmentos de las guías.\n"
        f"```json\n{datos}\n```\n"
        "Elegí la fuente y explicale qué le sugerís, por qué y cómo prepararse para hablarlo en su próxima consulta. "
        "Explicá el motivo con antecedentes, sin copiar los resultados del laboratorio ni el score."
    )
    with (closing(LLM()) if llm is None else nullcontext(llm)) as generador:
        respuesta = generador.generar(
            instrucciones=PROMPT_RECOMENDACION,
            entrada=entrada,
            esquema=Recomendacion,
            temperatura=0.3,
            max_tokens=450,
            permitir_texto_final=True,
        )
    opcion = parte_para_la_paciente(respuesta.opcion)
    if not opcion or respuesta.fuente > len(guias):
        return ""

    motivo = parte_para_la_paciente(respuesta.motivo)
    if not motivo:
        antecedentes = contexto["antecedentes"]
        motivo = next((
            texto for campo, texto in MOTIVOS_DOCUMENTADOS.items()
            if antecedentes.get(campo, {}).get("estado") == "sí"
        ), "")
    proximo_paso = parte_para_la_paciente(respuesta.proximo_paso) or (
        "Llevá a la próxima consulta los estudios que ya tengas y preguntá cómo adaptar esta sugerencia a tu situación."
    )
    partes = (opcion, motivo, proximo_paso)
    texto = " ".join(parte if parte.endswith((".", "?", "!")) else f"{parte}." for parte in partes if parte)
    guia = guias[respuesta.fuente - 1]
    return f"{texto}\n[{guia['fuente']} · p. {guia['pagina']}]"
