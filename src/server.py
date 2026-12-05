"""Servidor Flask para el formulario de preconsulta."""
import json
import re
import sys
from argparse import ArgumentParser
from datetime import date
from functools import partial
from pathlib import Path
from uuid import uuid4

from flask import Flask, jsonify, request, send_file

BASE = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(BASE))
    __package__ = "src"

from .agente import Agente
from .clinical_notes_reader import ClinicalNotesReader
from .llm import LLM
from .modelo import ModeloDiabetes
from .rag.docs.retriever import retrieve_documents
from .recommendations import generar_recomendacion


class HistorialVacio:
    def responder(self, paciente_id, pregunta):
        return {
            "estado": "sin evidencia suficiente",
            "detalle": "El historial clínico no está disponible para esta consulta.",
            "citas": [],
            "historial_disponible": False,
        }


def crear_app(modelo, carpeta=BASE / "datos" / "preconsultas"):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    llm = LLM()
    recomendacion = partial(generar_recomendacion, llm=llm)
    try:
        historial = ClinicalNotesReader(llm=llm)
    except (FileNotFoundError, ValueError) as exc:
        app.logger.warning("No se pudo abrir el índice clínico: %s", exc)
        historial = HistorialVacio()

    @app.get("/")
    def pagina():
        return send_file(BASE / "templates" / "preconsulta.html")

    @app.post("/api/preconsulta")
    def consultar():
        datos = request.get_json(silent=True)
        try:
            if not isinstance(datos, dict):
                raise ValueError("Enviá el formulario en formato JSON.")
            paciente = datos["paciente_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", paciente):
                raise ValueError("Revisá el ID del paciente.")
            fecha = date.fromisoformat(datos["fecha"])
            formulario = datos["formulario"]
            notas = datos["notas"]
            if not isinstance(formulario, dict) or not isinstance(notas, list) or len(notas) > 1:
                raise ValueError("Formulario o nota inválidos.")
            if notas:
                nota = notas[0]
                if not nota["nota_id"].strip() or not nota["texto"].strip():
                    raise ValueError("Completá el identificador y el texto de la nota.")
                date.fromisoformat(nota["fecha"])
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            return jsonify(error=f"Datos inválidos. {exc}"), 400

        try:
            destino = carpeta / uuid4().hex
            destino.mkdir(parents=True)
            contenido = json.dumps(datos, ensure_ascii=False, indent=2)
            (destino / "preconsulta.md").write_text(
                f"# Preconsulta {paciente} · {fecha}\n\n```json\n{contenido}\n```\n", encoding="utf-8")
            if notas:
                app.logger.info(
                    "La nota %s fue guardada en la preconsulta; "
                    "la sincronización del índice clínico es independiente.",
                    nota["nota_id"],
                )
            agente = Agente(
                modelo, historial,
                recuperar_guias=retrieve_documents,
                generar_recomendacion=recomendacion,
            )
            resultado = agente.ejecutar(paciente, formulario)
            return jsonify(resumen=resultado["resumen"])
        except Exception as exc:
            app.logger.exception("Error al procesar la preconsulta")
            return jsonify(error=f"{type(exc).__name__}: {exc}"), 500

    @app.errorhandler(413)
    def demasiado_grande(error):
        return jsonify(error="El formulario supera los 2 MB."), 413

    return app


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000, help="Puerto del servidor local")
    args = parser.parse_args()

    modelo = ModeloDiabetes("linear")
    modelo.entrenar_modelo()
    crear_app(modelo).run(host="127.0.0.1", port=args.port)
