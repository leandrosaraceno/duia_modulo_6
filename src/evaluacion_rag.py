"""Benchmark de recuperación, sin generación LLM. Ejecutar desde src/."""
import json
import re
import unicodedata
from pathlib import Path
from time import perf_counter
from statistics import mean
from hashlib import sha256

from .rag.notas.clinical_retriever import ClinicalNotesRetriever
from .rag.docs.retriever import get_retriever
from .rag.config import DOCUMENTS_CHROMA_DIR, COLLECTION_NAME

from chromadb import PersistentClient

BASE = Path(__file__).resolve().parent.parent


def normalizar(texto):
    """Normaliza Unicode, espacios y mayúsculas para comparar pasajes."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', texto)).strip().casefold()


def id_fragmento(texto):
    """Genera un identificador SHA-256 a partir del texto normalizado del fragmento."""
    return sha256(normalizar(texto).encode('utf-8')).hexdigest()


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


def cargar_casos(ruta):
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
    datos = coleccion.get(where={'corpus_id': corpus}, include=['documents'])
    return {id_fragmento(t): normalizar(t) for t in datos['documents']}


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


def ejecutar_caso(caso, ks, clinico, documental, corpus):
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
        ids = [id_fragmento(d.page_content) for d in docs]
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


def main():
    """Ejecuta el benchmark de recuperación, guarda el informe e imprime las métricas globales."""
    carpeta = BASE / 'benchmark'
    ks, casos = cargar_casos(carpeta / 'casos_rag.json')
    clinico = ClinicalNotesRetriever()
    documental = get_retriever()
    corpus = corpus_documental()
    informe = {'valores_k': ks, 'casos': [],
               'criterio': 'Notas por note_id; fragmentos documentales por texto normalizado. Etiquetas documentales parciales por pasajes.'}
    ruta = carpeta / 'resultados_rag.json'
    for caso in casos:
        print(f"Evaluando {caso['id']}...", flush=True)
        try:
            registro = ejecutar_caso(caso, ks, clinico, documental, corpus)
        except Exception as exc:
            registro = {'entrada_y_esperado': caso, 'error': type(exc).__name__, 'mensaje': str(exc)}
        informe['casos'].append(registro)
        informe['metricas_globales'] = agregar(informe['casos'], ks)
        ruta.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding='utf-8')
        print(registro.get('metricas', registro.get('mensaje')), flush=True)
    print('Resultados:', ruta)

    print("\n========== MÉTRICAS GLOBALES ==========")

    for tipo, datos in informe["metricas_globales"].items():

        print(f"\nRAG {tipo.upper()}")
        print(f"Casos evaluados: {datos['casos']}")
        print(f"Casos con referencias: {datos['casos_con_referencias_evaluados']}")
        print(f"Errores: {datos['errores']}\n")

        print(f"{'k':<6}{'Precision@k':<16}{'Recall@k':<16}{'MRR@k':<12}")
        print("-" * 50)

        for k, m in datos["por_k"].items():

            p = m["precision_media"]
            r = m["recall_medio"]
            mrr = m["mrr"]

            p = f"{p:.4f}" if p is not None else "N/A"
            r = f"{r:.4f}" if r is not None else "N/A"
            mrr = f"{mrr:.4f}" if mrr is not None else "N/A"

            print(f"{k:<6}{p:<16}{r:<16}{mrr:<12}")

    print("\nResultados:", ruta)


if __name__ == '__main__':
    main()


