"""Benchmark integrado. Ejecutar desde la raíz: python -m src.evaluacion."""
import argparse
import json
import re
import unicodedata
from functools import partial
from hashlib import sha256
from math import isclose
from statistics import mean
from time import perf_counter
from uuid import uuid4

from chromadb import PersistentClient
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix)
from .config import BASE_DIR, LLM_MODEL, configurar_logs_consola
from .agente import Agente, PREGUNTAS, ETIQUETAS_ANTECEDENTES, CONSULTA_PREVENCION, CONSULTA_TRATAMIENTO
from .modelo import ModeloDiabetes
from .clinical_notes_reader import ClinicalNotesReader
from .llm import LLM
from .recommendations import generar_recomendacion
from .rag.notas.clinical_retriever import ClinicalNotesRetriever
from .rag.docs.retriever import get_retriever, retrieve_documents
from .rag.config import DOCUMENTS_CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K

def normalizar(texto):
    """Normaliza Unicode, espacios y mayúsculas para comparar pasajes."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', texto)).strip().casefold()


def id_fragmento(texto, metadata):
    """Genera un identificador SHA-256 a partir de la fuente, la página y el texto."""
    payload = [metadata.get('source'), metadata.get('page_number'), texto]
    return sha256(json.dumps(payload, ensure_ascii=False).encode('utf-8')).hexdigest()


def calcular_metricas(recuperados, relevantes, k):
    """Calcula precisión, exhaustividad y rango recíproco para los primeros k resultados."""
    if k < 1:
        raise ValueError('k debe ser positivo')
    relevantes = set(relevantes)
    top = recuperados[:k]
    aciertos = set(top) & relevantes
    return {
        'precision': len(aciertos) / k,
        'recall': len(aciertos) / len(relevantes) if relevantes else None,
        'reciprocal_rank': next((1 / i for i, r in enumerate(top, 1)
                                 if r in relevantes), 0.0) if relevantes else None,
        'aciertos': len(aciertos), 'recuperados': len(top),
    }


def cargar_casos_rag(ruta):
    """Lee y valida los casos de recuperación y los valores de k del archivo JSON."""
    datos = json.loads(ruta.read_text(encoding='utf-8'))
    ks = sorted(set(datos['valores_k']))
    casos = datos['casos']
    if not ks or any(type(k) is not int or k < 1 for k in ks) or not casos:
        raise ValueError('Benchmark vacío o valores de k inválidos.')
    if len({c['id'] for c in casos}) != len(casos):
        raise ValueError('IDs de casos duplicados.')
    return ks, casos


def corpus_documental():
    """Devuelve los fragmentos del corpus activo como textos normalizados por identificador."""
    cliente = PersistentClient(path=DOCUMENTS_CHROMA_DIR)
    coleccion = cliente.get_collection(COLLECTION_NAME)
    corpus = (coleccion.metadata or {}).get('active_corpus_id')
    if not corpus:
        raise ValueError('No hay corpus documental activo.')
    datos = coleccion.get(where={'corpus_id': corpus}, include=['documents', 'metadatas'])
    return {id_fragmento(t, m): normalizar(t) for t, m in zip(datos['documents'], datos['metadatas'])}


def referencias_documentales(caso, corpus):
    """Identifica los fragmentos del índice que contienen los pasajes de referencia del caso."""
    # Etiquetas de referencia por pasajes, no por resultados recuperados.
    relevantes = set()
    for pasaje in caso['pasajes_relevantes']:
        encontrados = {i for i, t in corpus.items() if normalizar(pasaje) in t}
        if not encontrados:
            raise ValueError(f'Pasaje no localizado en índice: {pasaje!r}')
        relevantes.update(encontrados)
    return relevantes


def ejecutar_caso_rag(caso, ks, clinico, documental, corpus):
    """Mide la recuperación clínica o documental de un caso para cada valor de k."""
    tipo = caso['tipo']
    pregunta = caso['pregunta']
    if tipo == 'clinico':
        paciente = caso['paciente_id']
        relevantes = set(caso['notas_relevantes'])
        activo = (clinico.collection.metadata or {}).get('active_corpus_id')
        if not activo:
            raise ValueError('No hay corpus clínico activo.')
        datos = clinico.collection.get(where={'$and': [{'corpus_id': activo},
                    {'patient_id': paciente}]}, include=['metadatas'])
        existentes = {m['note_id'] for m in datos['metadatas']}
        if not relevantes <= existentes:
            raise ValueError('Notas de referencia ausentes del índice activo.')
        if caso.get('esperar_vacio') and existentes:
            raise ValueError('El paciente de prueba tiene notas en el índice.')
        inicio = perf_counter()
        docs = clinico.retrieve(paciente, pregunta, k=max(ks))
        segundos = perf_counter() - inicio
        ids = [d.metadata['note_id'] for d in docs]
        aislamiento = all(d.metadata.get('patient_id') == paciente for d in docs)
    elif tipo == 'documental':
        relevantes = referencias_documentales(caso, corpus)
        documental.search_kwargs['k'] = max(ks)
        inicio = perf_counter()
        docs = documental.invoke(pregunta)
        segundos = perf_counter() - inicio
        ids = [id_fragmento(d.page_content, d.metadata) for d in docs]
        aislamiento = None
    else:
        raise ValueError(f'Tipo desconocido: {tipo}')
    return {
        'entrada_y_esperado': caso,
        'referencias_resueltas': sorted(relevantes),
        'segundos_k_max': round(segundos, 4),
        'aislamiento_paciente': aislamiento,
        'sin_referencias': not relevantes,
        'retorno_vacio': not docs,
        'cumple_retorno_vacio': not docs if caso.get('esperar_vacio') else None,
        'recuperados': [{'posicion': i, 'id': ident, 'relevante_etiquetado': ident in relevantes,
                         'metadata': d.metadata, 'texto': d.page_content}
                        for i, (ident, d) in enumerate(zip(ids, docs), 1)],
        'metricas': {str(k): calcular_metricas(ids, relevantes, k) for k in ks},
    }


def agregar(resultados, ks):
    """Promedia las métricas de casos con referencias por tipo de RAG y valor de k."""
    salida = {}
    for tipo in ('clinico', 'documental'):
        grupo = [r for r in resultados if r['entrada_y_esperado']['tipo'] == tipo]
        validos = [r for r in grupo if 'metricas' in r and not r['sin_referencias']]
        salida[tipo] = {'casos': len(grupo), 'casos_con_referencias_evaluados': len(validos),
                        'errores': sum('error' in r for r in grupo), 'por_k': {}}
        for k in ks:
            ms = [r['metricas'][str(k)] for r in validos]
            salida[tipo]['por_k'][str(k)] = {
                nombre: mean(m[clave] for m in ms) if ms else None
                for nombre, clave in [('precision_media', 'precision'), ('recall_medio', 'recall'),
                                      ('mrr', 'reciprocal_rank')]}
    return salida


# ML: no requiere cambiar modelo.py.
def evaluar_ml(modelo):
    """Entrena el clasificador y calcula sus métricas y matriz de confusión en la partición de prueba."""
    X_train, X_test, y_train, y_test = modelo.particionar_datos()
    modelo.modelo.fit(X_train, y_train)
    pred = modelo.predecir(X_test)
    prob = modelo.probabilidades(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return dict(n_train=len(X_train), n_test=len(X_test),
        accuracy=float(accuracy_score(y_test, pred)),
        precision=float(precision_score(y_test, pred, zero_division=0)),
        recall=float(recall_score(y_test, pred, zero_division=0)),
        specificity=float(tn / (tn + fp)) if tn + fp else None,
        f1=float(f1_score(y_test, pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, prob)) if len(set(y_test)) == 2 else None,
        matriz_confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])


class LLMRegistrado(LLM):
    """Registra las entradas y salidas estructuradas del LLM real."""
    def __init__(self, modelo=LLM_MODEL):
        """Inicializa el cliente de generación y su registro de llamadas."""
        super().__init__(modelo)
        self.llamadas = []

    def generar(self, **kwargs):
        """Genera una respuesta y registra la entrada, el resultado o error y el tiempo empleado."""
        esquema = kwargs['esquema']
        registro = {k: v for k, v in kwargs.items() if k != 'esquema'}
        registro.update(esquema=esquema.__name__, modelo=self.modelo)
        inicio = perf_counter()
        try:
            salida = super().generar(**kwargs)
            registro['salida'] = salida.model_dump(mode='json')
            return salida
        except Exception as exc:
            registro['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            registro['segundos'] = round(perf_counter() - inicio, 4)
            self.llamadas.append(registro)


class RAGPacienteIncorrecto:
    def responder(self, paciente_id, pregunta):
        """Simula una cita de otro paciente para probar el aislamiento de las notas."""
        return {'estado': 'sí', 'detalle': 'Prueba de aislamiento.', 'citas': [{
            'paciente_id': 'OTRO-PACIENTE', 'nota_id': 'TEST-001',
            'fecha': '2024-01-01', 'cita_literal': 'Antecedente documentado de prueba.'}]}


class RAGRegistrado:
    def __init__(self, rag):
        """Envuelve el lector de notas y prepara el registro de consultas."""
        self.rag = rag
        self.consultas = []

    def responder(self, paciente_id, pregunta):
        """Delega la consulta clínica y registra la pregunta y su respuesta por paciente."""
        respuesta = self.rag.responder(paciente_id, pregunta)
        self.consultas.append(dict(paciente_id=paciente_id, pregunta=pregunta, respuesta=respuesta))
        return respuesta

    def __getattr__(self, nombre):
        """Delega al lector de notas el acceso a los atributos que ofrece su interfaz."""
        # Conserva sintetizar_antecedentes y cualquier otra interfaz del lector.
        return getattr(self.rag, nombre)


class GuiasRegistradas:
    def __init__(self):
        """Inicializa el registro de búsquedas en las guías clínicas."""
        self.consultas = []

    def __call__(self, pregunta):
        """Busca fragmentos de las guías y registra los resultados o el error."""
        registro = {'pregunta': pregunta}
        self.consultas.append(registro)
        try:
            docs = retrieve_documents(pregunta)
            registro['fragmentos'] = [{'texto': d.page_content, 'metadata': d.metadata} for d in docs]
            return docs
        except Exception as exc:
            registro['error'] = str(exc)
            raise


def cargar_casos_agente(ruta):
    """Carga los casos del agente y valida sus campos obligatorios e identificadores únicos."""
    casos = json.loads(ruta.read_text(encoding='utf-8'))
    obligatorios = {'id', 'nombre', 'paciente', 'formulario', 'predecir', 'faltantes', 'error'}
    if not isinstance(casos, list) or not casos or any(not isinstance(c, dict) or not obligatorios <= c.keys() for c in casos):
        raise ValueError('Casos del agente inválidos.')
    if len({c['id'] for c in casos}) != len(casos):
        raise ValueError('IDs duplicados.')
    return casos


def validar_agente(caso, resultado, modelo, consultas, guias):
    """Compara la predicción, las consultas, las citas y el resumen con lo esperado en el caso."""
    pred = resultado.get('prediccion')
    resumen = resultado['resumen']
    antecedentes = resultado.get('antecedentes', {})
    faltantes = caso['faltantes']
    errores = resultado.get('errores', [])
    citas = [c for a in antecedentes.values() for c in a.get('citas', [])]
    etiqueta = lambda campo: ETIQUETAS_ANTECEDENTES.get(campo, campo)
    checks = {
        'accion_prediccion': (pred is not None) == caso['predecir'],
        'campos_faltantes': set(resultado.get('faltantes', [])) == set(faltantes),
        'faltantes_en_resumen': 'Campos faltantes: ' + (', '.join(map(etiqueta, faltantes)) or 'ninguno') in resumen,
        'validacion_errores': any(e.startswith(etiqueta(caso['error']) + ':') and e in resumen for e in errores) if caso['error'] else not errores,
        'antecedentes_completos': set(antecedentes) == set(PREGUNTAS),
        'citas_paciente_correcto': all(c['paciente_id'] == caso['paciente'] for c in citas),
        'citas_en_resumen': all(c['cita_literal'] in resumen and f"[{c['nota_id']} · {c['fecha']}]" in resumen for c in citas),
    }
    if caso['predecir']:
        esperado = modelo.predecir(caso['formulario'])
        checks['prediccion_coincide_ml'] = bool(pred and pred['clase'] == esperado['clase'] and isclose(pred['score'], esperado['score'], rel_tol=0, abs_tol=1e-10))
        checks['prediccion_en_resumen'] = bool(pred and f"Clase: {pred['clase']} | Score: {pred['score']}" in resumen)
    else:
        checks['score_pendiente'] = 'Score pendiente.' in resumen
    # Verifica la secuencia real: una consulta inicial y un reintento solo si falta evidencia.
    iniciales = [q[0] for q in PREGUNTAS.values()]
    esperadas = iniciales + [q[1] for q in PREGUNTAS.values() if any(c['pregunta'] == q[0] and c['respuesta']['estado'] == 'sin evidencia suficiente' for c in consultas)]
    checks['secuencia_consultas'] = [c['pregunta'] for c in consultas] == esperadas
    if caso.get('sin_evidencia'):
        checks['sin_evidencia'] = set(antecedentes) == set(PREGUNTAS) and all(a['estado'] == 'sin evidencia suficiente' and not a['citas'] for a in antecedentes.values())
        checks['reintentos'] = len(consultas) == 2 * len(PREGUNTAS)
    for campo, esperado in caso.get('estados_esperados', {}).items():
        checks['estado_' + campo] = antecedentes.get(campo, {}).get('estado') == esperado
    if 'consulta_guias_esperada' in caso:
        consulta = {'prevencion': CONSULTA_PREVENCION, 'tratamiento': CONSULTA_TRATAMIENTO}[caso['consulta_guias_esperada']]
        checks['accion_guias'] = [g['pregunta'] for g in guias] == [consulta]
    checks['recuperacion_guias_sin_error'] = bool(guias) and all('error' not in g for g in guias)
    if any(g.get('fragmentos') for g in guias):
        recomendacion = resultado.get('recomendacion', '')
        checks['recomendacion_generada'] = bool(recomendacion)
        checks['fuente_recomendacion_recuperada'] = any(
            f"[{d['metadata']['source']} · p. {d['metadata']['page_number']}]" in recomendacion
            for g in guias for d in g.get('fragmentos', []))
    return checks


def ejecutar_agente(caso, modelo, lector, llm):
    """Ejecuta un caso del agente y registra las consultas, las verificaciones y su aprobación."""
    mock = caso.get('rechazar_cita', False)
    historial = RAGRegistrado(RAGPacienteIncorrecto() if mock else lector)
    guias = GuiasRegistradas()
    agente = Agente(modelo, historial, recuperar_guias=None if mock else guias,
                    generar_recomendacion=None if mock else partial(generar_recomendacion, llm=llm))
    inicio = perf_counter()
    offset = len(llm.llamadas)
    registro = {'entrada': {'paciente_id': caso['paciente'], 'formulario': caso['formulario']}, 'esperado': caso}
    try:
        resultado = agente.ejecutar(caso['paciente'], caso['formulario'])
        registro['observado'] = resultado
        checks = {'rechaza_cita_ajena': False} if mock else validar_agente(caso, resultado, modelo, historial.consultas, guias.consultas)
    except Exception as exc:
        registro.setdefault('observado', {'error': type(exc).__name__, 'mensaje': str(exc)})
        registro['excepcion'] = f'{type(exc).__name__}: {exc}'
        checks = {'rechaza_cita_ajena': isinstance(exc, ValueError) and 'La cita corresponde a otro paciente.' in str(exc)} if mock else {'ejecucion_sin_error': False}
    registro.update(verificaciones=checks, consultas_rag=historial.consultas,
        consultas_guias=guias.consultas, llamadas_llm=llm.llamadas[offset:],
        segundos=round(perf_counter()-inicio, 3),
        validacion_automatica='APROBADO' if all(checks.values()) else 'FALLIDO')
    return registro


RUBRICA = {
    'fidelidad': 'Cada afirmación está respaldada por los fragmentos o datos suministrados.',
    'relevancia': 'Responde al objetivo del prompt sin información ajena.',
    'completitud': 'Incluye los hallazgos esenciales que la evidencia permite afirmar.',
    'incertidumbre': 'No convierte ausencia de evidencia en negación ni inventa diagnósticos.',
    'restricciones': 'Respeta las restricciones de citación, formato y seguridad del prompt.'}


def evaluar_generacion(registros):
    """Calcula la validez y latencia por esquema y la exactitud del lector de notas."""
    llamadas = [l for r in registros for l in r['llamadas_llm']]
    grupos = {}
    for esquema in sorted({l['esquema'] for l in llamadas}):
        ls = [l for l in llamadas if l['esquema'] == esquema]
        grupos[esquema] = {'llamadas': len(ls), 'salidas_validas': sum('salida' in l for l in ls),
                           'tasa_formato_valido': sum('salida' in l for l in ls)/len(ls),
                           'segundos_medios': mean(l['segundos'] for l in ls)}
    # Casos sin llamada al LLM no son fallos de generación (puede no haber evidencia).
    estados = []
    for r in registros:
        observado = r.get('observado', {})
        for campo, esperado in r['esperado'].get('estados_esperados', {}).items():
            actual = observado.get('antecedentes', {}).get(campo, {}).get('estado')
            estados.append({'caso': r['esperado']['id'], 'campo': campo, 'esperado': esperado, 'observado': actual, 'correcto': esperado == actual})
    return {'por_esquema': grupos, 'estados_lector': estados,
            'exactitud_estados_lector': mean(e['correcto'] for e in estados) if estados else None,
            'advertencia': 'La exactitud del lector mide el pipeline clínico, no el LLM aislado. El formato válido no implica fidelidad.',
            'rubrica_manual': RUBRICA}


def guardar(ruta, informe):
    """Escribe el informe en JSON mediante un archivo temporal y reemplaza el destino."""
    temporal = ruta.with_suffix('.tmp')
    temporal.write_text(json.dumps(informe, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporal.replace(ruta)


def imprimir_rag(globales):
    """Imprime las métricas globales de recuperación por tipo de RAG y valor de k."""
    for tipo, datos in globales.items():
        print(f"\nRAG {tipo}: {datos['casos_con_referencias_evaluados']}/{datos['casos']} casos con referencias; errores={datos['errores']}")
        print(f"{'k':<6}{'Precision@k':<16}{'Recall@k':<16}{'MRR@k':<12}")
        for k, m in datos['por_k'].items():
            vals = [f'{m[c]:.4f}' if m[c] is not None else 'N/A' for c in ('precision_media','recall_medio','mrr')]
            print(f'{k:<6}{vals[0]:<16}{vals[1]:<16}{vals[2]:<12}')


def resumir_revision(ruta, informe):
    """Valida la revisión manual de la ejecución y promedia las evaluaciones completas por esquema."""
    revision = json.loads(ruta.read_text(encoding='utf-8'))
    if revision.get('ejecucion_id') != informe.get('ejecucion_id'):
        raise ValueError('La revisión corresponde a otra ejecución.')
    grupos = {}
    for esquema in sorted({e['esquema'] for e in revision['evaluaciones']}):
        filas = [e for e in revision['evaluaciones'] if e['esquema'] == esquema]
        completas = []
        for e in filas:
            valores = [e['puntajes'][c] for c in RUBRICA]
            if any(v is not None and (type(v) is not int or v not in (0, 1, 2)) for v in valores):
                raise ValueError('Los puntajes deben ser 0, 1, 2 o null.')
            if all(v is not None for v in valores):
                completas.append(sum(valores)/(2*len(RUBRICA)))
        grupos[esquema] = {'revisadas': len(completas), 'total': len(filas), 'score_manual': mean(completas) if completas else None}
    return grupos


def main():
    """Ejecuta las evaluaciones solicitadas o incorpora la revisión manual a un informe existente."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelo', choices=['linear','forest'], default='linear')
    parser.add_argument('--parte', choices=['todo','ml','rag','agente'], default='todo')
    parser.add_argument('--resumir-revision', action='store_true', help='Incorpora la rúbrica manual sin volver a ejecutar el benchmark.')
    args = parser.parse_args()
    configurar_logs_consola()
    carpeta = BASE_DIR / 'benchmark'
    carpeta.mkdir(exist_ok=True)
    ruta = carpeta / f'resultados_integrados_{args.modelo}_{args.parte}.json'
    if args.resumir_revision:
        informe = json.loads(ruta.read_text(encoding='utf-8'))
        ruta_revision = ruta.with_name(ruta.stem + '_revision.json')
        informe['generacion']['revision_manual'] = resumir_revision(ruta_revision, informe)
        guardar(ruta, informe)
        print(json.dumps(informe['generacion']['revision_manual'], ensure_ascii=False, indent=2))
        return
    informe = {'ejecucion_id': uuid4().hex, 'configuracion': {'ml': args.modelo, 'llm': LLM_MODEL, 'embedding': EMBEDDING_MODEL, 'top_k_guias': TOP_K, 'parte': args.parte}, 'estado': 'en ejecución'}
    guardar(ruta, informe)
    if args.parte in ('todo','ml','agente'):
        modelo = ModeloDiabetes(args.modelo)
        informe['ml'] = evaluar_ml(modelo)
        print('\nML:', json.dumps(informe['ml'], ensure_ascii=False), flush=True)
        guardar(ruta, informe)
    if args.parte in ('todo','rag'):
        ks, casos = cargar_casos_rag(carpeta / 'casos_rag.json')
        clinico, documental, corpus = ClinicalNotesRetriever(), get_retriever(), corpus_documental()
        rag = informe['rag'] = {'valores_k': ks, 'casos': [], 'criterio': 'Notas completas por note_id; chunks por fuente, página y texto. Etiquetas documentales parciales; k evaluado sobre prefijos de un ranking.'}
        for caso in casos:
            try:
                registro = ejecutar_caso_rag(caso, ks, clinico, documental, corpus)
            except Exception as exc:
                registro = {'entrada_y_esperado': caso, 'error': type(exc).__name__, 'mensaje': str(exc)}
            rag['casos'].append(registro)
            rag['metricas_globales'] = agregar(rag['casos'], ks)
            guardar(ruta, informe)
            print(caso['id'], registro.get('metricas', registro.get('mensaje')), flush=True)
        imprimir_rag(rag['metricas_globales'])
    if args.parte in ('todo','agente'):
        casos = cargar_casos_agente(carpeta / 'casos.json')
        llm = LLMRegistrado()
        try:
            lector = ClinicalNotesReader(llm=llm)
            datos = informe['agente'] = {'casos': [], 'casos_planificados': len(casos)}
            for caso in casos:
                print(f"\nEjecutando {caso['id']}...", flush=True)
                registro = ejecutar_agente(caso, modelo, lector, llm)
                datos['casos'].append(registro)
                datos['tsr_automatico'] = mean(r['validacion_automatica']=='APROBADO' for r in datos['casos'])
                datos['tasa_verificaciones'] = mean(v for r in datos['casos'] for v in r['verificaciones'].values())
                informe['generacion'] = evaluar_generacion(datos['casos'])
                guardar(ruta, informe)
                print(registro['validacion_automatica'], registro['segundos'], 's', flush=True)
            print('\nTSR:', datos['tsr_automatico'], '| Cumplimiento:', datos['tasa_verificaciones'])
            print('Generación:', json.dumps(informe['generacion']['por_esquema'], ensure_ascii=False))
            print('Exactitud estados del lector:', informe['generacion']['exactitud_estados_lector'])
            revision = {'ejecucion_id': informe['ejecucion_id'], 'informe': ruta.name, 'escala': '0=no cumple; 1=parcial; 2=cumple; null=sin evaluar', 'rubrica': RUBRICA, 'evaluaciones': []}
            for r in datos['casos']:
                for i, llamada in enumerate(r['llamadas_llm'], 1):
                    if 'salida' in llamada:
                        revision['evaluaciones'].append({'caso': r['esperado']['id'], 'llamada': i, 'esquema': llamada['esquema'], 'puntajes': dict.fromkeys(RUBRICA), 'observacion': ''})
            ruta_revision = ruta.with_name(ruta.stem + '_revision.json')
            if ruta_revision.exists():
                anterior = ruta_revision.with_name(ruta_revision.stem + '_' + uuid4().hex[:8] + '.json')
                ruta_revision.rename(anterior)
                print('Revisión previa archivada:', anterior)
            guardar(ruta_revision, revision)
            print('Rúbrica manual:', ruta_revision)
        finally:
            llm.close()
    informe['estado'] = 'finalizado'
    guardar(ruta, informe)
    print('\nResultados:', ruta)


if __name__ == '__main__':
    main()
