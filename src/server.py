"""Servidor local Flask: preconsulta y evaluación agregada."""
import json
import re
import sys
import subprocess
from argparse import ArgumentParser
from datetime import date, datetime
from functools import partial
from pathlib import Path
from threading import Lock
from statistics import mean
from uuid import uuid4
from flask import Flask, jsonify, request, send_file

BASE = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(BASE))
    __package__ = 'src'

from .agente import Agente
from .clinical_notes_reader import ClinicalNotesReader
from .llm import LLM
from .modelo import ModeloDiabetes
from .rag.docs.retriever import retrieve_documents
from .recommendations import generar_recomendacion
from .evaluacion import evaluar_ml
from .config import LLM_MODEL, configurar_logs_consola
from .rag.config import EMBEDDING_MODEL, TOP_K

class HistorialVacio:
    def responder(self, paciente_id, pregunta):
        """Informa que el historial clínico está indisponible y devuelve una respuesta sin citas."""
        return {'estado': 'sin evidencia suficiente', 'detalle': 'El historial clínico no está disponible para esta consulta.', 'citas': [], 'historial_disponible': False}


def crear_app(modelo, carpeta=BASE / 'datos' / 'preconsultas', *, tipo_modelo='linear'):
    """Prepara el clasificador y el historial clínico, y registra las rutas de Flask."""
    configurar_logs_consola()
    app = Flask(__name__, static_folder=str(BASE / 'templates'), static_url_path='/static')
    app.logger.setLevel('INFO')
    app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
    app.logger.info('Entrenando y evaluando el modelo de machine learning.')
    metricas_ml = evaluar_ml(modelo)  # Entrena una vez y evalúa el mismo clasificador que sirve las consultas.
    app.logger.info('Entrenamiento y evaluación del modelo finalizados.')
    llm = LLM()
    recomendacion = partial(generar_recomendacion, llm=llm)
    bloqueo = Lock()  # Evita preconsultas y benchmarks simultáneos en este proceso local.
    ruta_reporte = BASE / 'benchmark' / f'resultados_integrados_{tipo_modelo}_todo.json'
    app.logger.info('Abriendo el índice RAG de antecedentes.')
    try:
        historial = ClinicalNotesReader(llm=llm)
    except (FileNotFoundError, ValueError) as exc:
        app.logger.warning('No se pudo abrir el índice clínico: %s', exc)
        historial = HistorialVacio()
    else:
        app.logger.info('Índice RAG de antecedentes listo.')

    @app.get('/')
    def pagina():
        """Entrega la página de preconsulta al navegador."""
        return send_file(BASE / 'templates' / 'preconsulta.html')

    @app.get('/api/evaluacion')
    def consultar_evaluacion():
        """Devuelve las métricas del clasificador y agrega las del benchmark si el informe es válido."""
        # No se envían historias, prompts, fragmentos ni resultados individuales del benchmark.
        respuesta = {'ml': metricas_ml, 'modelo_actual': tipo_modelo, 'estado_reporte': 'no disponible'}
        try:
            informe = json.loads(ruta_reporte.read_text(encoding='utf-8'))
            config = informe.get('configuracion', {})
            respuesta['configuracion'] = {k: config.get(k) for k in ('ml', 'llm', 'embedding', 'top_k_guias', 'parte')}
            respuesta['fecha_reporte'] = datetime.fromtimestamp(ruta_reporte.stat().st_mtime).astimezone().isoformat(timespec='seconds')
            compatible = all(config.get(k) == v for k,v in {'ml':tipo_modelo,'llm':LLM_MODEL,'embedding':EMBEDDING_MODEL,'top_k_guias':TOP_K,'parte':'todo'}.items())
            if not compatible:
                respuesta['estado_reporte'] = 'incompatible'
                return jsonify(respuesta)
            if informe.get('estado') != 'finalizado':
                respuesta['estado_reporte'] = informe.get('estado', 'no disponible')
                return jsonify(respuesta)

            # Comprueba las etiquetas originales, no solo la cantidad de casos.
            casos_actuales = json.loads((BASE / 'benchmark' / 'casos.json').read_text(encoding='utf-8'))
            rag_actual = json.loads((BASE / 'benchmark' / 'casos_rag.json').read_text(encoding='utf-8'))
            a = informe.get('agente', {})
            r = informe.get('rag', {})
            casos = a.get('casos', [])
            if ([c.get('esperado') for c in casos] != casos_actuales
                    or [c.get('entrada_y_esperado') for c in r.get('casos', [])] != rag_actual['casos']
                    or r.get('valores_k') != sorted(set(rag_actual['valores_k']))):
                respuesta['estado_reporte'] = 'desactualizado'
                return jsonify(respuesta)

            respuesta['estado_reporte'] = 'finalizado'
            respuesta['agente'] = {k: a.get(k) for k in ('tsr_automatico', 'tasa_verificaciones', 'casos_planificados')}
            tiempos = [c['segundos'] for c in casos if isinstance(c.get('segundos'), (int, float))]
            aprobados = sum(c.get('validacion_automatica') == 'APROBADO' for c in casos)
            respuesta['agente'].update(
                casos_ejecutados=len(casos),
                casos_aprobados=aprobados,
                casos_fallidos=sum(c.get('validacion_automatica') == 'FALLIDO' for c in casos),
                segundos_medios=mean(tiempos) if tiempos else None,
                segundos_totales=sum(tiempos) if tiempos else None,
            )
            respuesta['rag'] = {'metricas_globales': r.get('metricas_globales', {}), 'valores_k': r.get('valores_k', [])}
            g = informe.get('generacion', {})
            respuesta['generacion'] = {k: g.get(k) for k in ('por_esquema', 'exactitud_estados_lector', 'revision_manual')}
            esquemas = list((g.get('por_esquema') or {}).values())
            llamadas = sum(e['llamadas'] for e in esquemas)
            validas = sum(e['salidas_validas'] for e in esquemas)
            respuesta['generacion'].update(
                llamadas_totales=llamadas,
                salidas_validas_totales=validas,
                tasa_formato_valido=validas / llamadas if llamadas else None,
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            app.logger.warning('No hay un reporte integrado legible.')
        return jsonify(respuesta)

    @app.post('/api/evaluacion/ejecutar')
    def ejecutar_evaluacion():
        """Ejecuta el benchmark completo en un subproceso con acceso exclusivo."""
        # Operación costosa, solo para esta aplicación local. No acepta comandos del navegador.
        if not bloqueo.acquire(blocking=False):
            return jsonify(error='Hay otra operación en curso.'), 409
        try:
            subprocess.run([sys.executable, '-m', 'src.evaluacion', '--modelo', tipo_modelo, '--parte', 'todo'], cwd=BASE, check=True)
            return jsonify(ok=True)
        except (OSError, subprocess.CalledProcessError):
            app.logger.exception('Falló el benchmark')
            return jsonify(error='Falló el benchmark. Revisá la terminal del servidor.'), 500
        finally:
            bloqueo.release()

    @app.post('/api/preconsulta')
    def consultar():
        """Valida y guarda el formulario, ejecuta el agente y devuelve el resultado en JSON."""
        datos = request.get_json(silent=True)
        try:
            if not isinstance(datos, dict):
                raise ValueError('Enviá el formulario en formato JSON.')
            paciente = datos['paciente_id']
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', paciente):
                raise ValueError('Revisá el ID del paciente.')
            fecha = date.fromisoformat(datos['fecha'])
            formulario = datos['formulario']
            if not isinstance(formulario, dict):
                raise ValueError('Formulario inválido.')
        except (KeyError, ValueError, TypeError) as exc:
            return jsonify(error=f'Datos inválidos. {exc}'), 400
        if not bloqueo.acquire(blocking=False):
            return jsonify(error='Hay otra operación en curso.'), 409
        try:
            app.logger.info('Guardando el formulario de preconsulta.')
            destino = carpeta / uuid4().hex
            destino.mkdir(parents=True)
            contenido = json.dumps(
                {'paciente_id': paciente, 'fecha': datos['fecha'], 'formulario': formulario},
                ensure_ascii=False,
                indent=2,
            )
            (destino / 'preconsulta.md').write_text(f'# Preconsulta {paciente} · {fecha}\n\n```json\n{contenido}\n```\n', encoding='utf-8')
            app.logger.info('Formulario de preconsulta guardado.')
            agente = Agente(modelo, historial, recuperar_guias=retrieve_documents, generar_recomendacion=recomendacion)
            resultado = agente.ejecutar(paciente, formulario)
            return jsonify(resumen=resultado['resumen'], prediccion=resultado.get('prediccion'), metricas=metricas_ml)
        except Exception:
            app.logger.exception('Error al procesar la preconsulta')
            return jsonify(error='No se pudo procesar la preconsulta. Revisá la terminal.'), 500
        finally:
            bloqueo.release()

    @app.errorhandler(413)
    def demasiado_grande(error):
        """Devuelve un error 413 en JSON si la solicitud supera el límite de tamaño."""
        return jsonify(error='El formulario supera los 2 MB.'), 413
    return app

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--modelo', choices=['linear','forest'], default='linear')
    args = parser.parse_args()
    crear_app(ModeloDiabetes(args.modelo), tipo_modelo=args.modelo).run(host='127.0.0.1', port=args.port)
