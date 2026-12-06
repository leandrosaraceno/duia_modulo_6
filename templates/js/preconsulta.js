const form = document.querySelector('#ficha');
    const salida = document.querySelector('#salida');
    const estado = document.querySelector('#estado');
    const resultadosModelo = document.querySelector('#resultados-modelo');
    const camposNumericos = ['edad', 'imc', 'glucosa', 'a1c'];

    // Variables categóricas

    const campos = Object.entries({
        antecedente_familiar_diabetes: 'Antecedente familiar de diabetes',
        fumador_actual: 'Fumador actual',
        hipertension_previa: 'Hipertensión previa'
    });

    for (const [nombre, titulo] of campos) {

        const label = document.createElement('label');
        label.textContent = titulo;

        const select = document.createElement('select');
        select.name = nombre;

        for (const [texto, valor] of [
            ['Sin declarar', ''],
            ['Sí', 'sí'],
            ['No', 'no']
        ]) {
            select.add(new Option(texto, valor));
        }

        label.append(select);

        document.querySelector('#categorias').append(label);
    }

    // Fecha actual

    const f = form.elements;
    const hoy = new Date();

    f.fecha.value = [
        hoy.getFullYear(),
        String(hoy.getMonth() + 1).padStart(2, '0'),
        String(hoy.getDate()).padStart(2, '0')
    ].join('-');

    // Restablece los mensajes y oculta los resultados al editar el formulario.
    form.addEventListener('input', () => {

        for (const campo of form.querySelectorAll('input')) {
            campo.setCustomValidity('');
        }

        estado.textContent = '';
        salida.textContent = 'Pendiente de envío.';
        resultadosModelo.hidden = true;

    });

    /** Muestra la clase y el puntaje del clasificador o el estado pendiente. */
    function mostrarResultadosModelo(resultado) {

        const prediccion = resultado.prediccion;


        const clase = document.querySelector('#clase');
        const score = document.querySelector('#score');
        const scoreFill = document.querySelector('#score-fill');

        // Predicción individual

        if (prediccion && Number.isFinite(prediccion.score)) {

            if (prediccion.clase === 1) {
                clase.textContent = 'Positivo (1)';
            } else if (prediccion.clase === 0) {
                clase.textContent = 'Negativo (0)';
            } else {
                clase.textContent = 'No disponible';
            }

            const porcentaje = prediccion.score * 100;

            score.textContent = porcentaje.toFixed(2) + '%';

            scoreFill.value = Math.max(0, Math.min(100, porcentaje));

        } else {

            clase.textContent = 'Pendiente';
            score.textContent = 'No disponible';
            scoreFill.value = 0;

        }

        resultadosModelo.hidden = false;

    }

    /** Convierte los campos del formulario en una lista de etiquetas y valores. */
    function crearListaFormulario(texto) {
        const filas = texto.trim().split(/\r?\n/).map(linea => linea.match(/^\s*([^:]+):\s*(.*)$/));
        if (filas.some(fila => !fila)) return null;

        const lista = document.createElement('dl');
        lista.className = 'resumen-formulario';
        for (const [, campo, valor] of filas) {
            const nombre = campo.trim();
            const fila = document.createElement('div');
            const etiqueta = document.createElement('dt');
            const dato = document.createElement('dd');
            etiqueta.textContent = camposNumericos.includes(nombre)
                ? f[nombre].labels[0]?.textContent.trim() || nombre
                : nombre;
            dato.textContent = valor;
            fila.append(etiqueta, dato);
            lista.append(fila);
        }
        return lista;
    }

    /** Presenta el resumen del agente con encabezados, separadores y campos del formulario. */
    function mostrarResumen(resumen) {
        const encabezados = [
            { titulo: 'Formulario', etiqueta: 'h3' },
            { titulo: 'Resultado del clasificador académico', etiqueta: 'h3', clase: 'resumen-clasificador' },
            { titulo: 'Síntesis de antecedentes', etiqueta: 'h3', divisor: true },
            { titulo: 'Notas utilizadas', etiqueta: 'h4' },
            {
                titulo: 'Recomendación para conversar con tu equipo de salud',
                etiqueta: 'h3',
                divisor: true,
                despuesDe: '\n\nCampos faltantes: '
            }
        ];
        const contenido = document.createDocumentFragment();
        let seccion = '';
        /** Agrega el contenido de la sección como lista del formulario o bloque de texto. */
        const agregarTexto = texto => {
            if (!texto) return;
            const lista = seccion === 'Formulario' ? crearListaFormulario(texto) : null;
            if (lista) {
                contenido.append(lista);
                return;
            }
            const bloque = document.createElement('div');
            bloque.className = 'resumen-texto';
            bloque.textContent = texto;
            contenido.append(bloque);
        };

        let inicio = 0;
        for (const { titulo, etiqueta, clase, divisor, despuesDe } of encabezados) {
            const marca = `\n\n${titulo}\n`;
            const desde = despuesDe ? Math.max(inicio, resumen.lastIndexOf(despuesDe)) : inicio;
            const posicion = resumen.indexOf(marca, desde);
            if (posicion === -1) continue;

            agregarTexto(resumen.slice(inicio, posicion));
            if (divisor) {
                const separador = document.createElement('hr');
                separador.className = 'separador';
                contenido.append(separador);
            }
            const encabezado = document.createElement(etiqueta);
            if (clase) encabezado.className = clase;
            encabezado.textContent = titulo;
            contenido.append(encabezado);
            seccion = titulo;
            inicio = posicion + marca.length;
        }
        agregarTexto(resumen.slice(inicio));
        salida.replaceChildren(contenido);
    }

    // Valida y envía la preconsulta a Flask, y muestra el resultado o el error.
    form.addEventListener('submit', async event => {

        event.preventDefault();

        const formulario = {};

        // Variables numéricas

        for (const nombre of camposNumericos) {

            const input = f[nombre];

            if (input.value && input.valueAsNumber <= 0) {
                input.setCustomValidity('Ingresá un valor positivo.');
            }

            formulario[nombre] =
                input.value ? input.valueAsNumber : null;

        }

        // Variables categóricas

        for (const [nombre] of campos) {
            formulario[nombre] = f[nombre].value || null;
        }

        if (!form.reportValidity()) return;

        const datos = {
            paciente_id: f.paciente_id.value,
            fecha: f.fecha.value,
            formulario: formulario
        };

        if (location.protocol === 'file:') {

            estado.textContent =
                'Abrí en el navegador la dirección que muestra ' +
                'el servidor en la terminal.';

            return;

        }

        // Deshabilitar controles durante el procesamiento

        const controles = [
            ...form.querySelectorAll('input, select, button')
        ];

        controles.forEach(control => control.disabled = true);

        resultadosModelo.hidden = true;

        salida.textContent = 'Esperando el resumen del agente…';

        estado.textContent = 'Procesando la preconsulta…';

        try {

            const respuesta = await fetch('/api/preconsulta', {

                method: 'POST',

                headers: {
                    'Content-Type': 'application/json'
                },

                body: JSON.stringify(datos)

            });

            const resultado = await respuesta.json();

            if (!respuesta.ok) {
                throw new Error(resultado.error || 'Error del servidor.');
            }

            // Mostrar resultados de Machine Learning

            mostrarResultadosModelo(resultado);

            // Mostrar resumen del agente

            mostrarResumen(resultado.resumen || 'Resumen no disponible.');

            estado.textContent = 'Preconsulta procesada.';

            resultadosModelo.scrollIntoView({
                block: 'start',
                behavior: 'smooth'
            });

        } catch (error) {

            resultadosModelo.hidden = true;

            salida.textContent = 'Sin resultado.';

            estado.textContent =
                'No se pudo completar el envío. ' + error.message;

        } finally {

            controles.forEach(control => control.disabled = false);

        }

    });

// Panel independiente de evaluación: solo métricas agregadas.
// Navegación: conservar el estado de ambos paneles.
for (const nombre of ['preconsulta', 'evaluacion']) {
    // Activa la pestaña elegida y actualiza su estado de accesibilidad.
    document.getElementById('tab-' + nombre).addEventListener('click', () => {
        for (const otro of ['preconsulta', 'evaluacion']) {
            document.getElementById('panel-' + otro).hidden = otro !== nombre;
            document.getElementById('tab-' + otro).setAttribute('aria-pressed', String(otro === nombre));
        }
    });
}
const estadoEval = document.querySelector('#estado-evaluacion');
const botonEval = document.querySelector('#ejecutar-evaluacion');
const botonActualizar = document.querySelector('#actualizar-evaluacion');
/** Formatea una métrica como decimal o porcentaje y marca los valores indisponibles. */
const formato = (v, porcentaje = false) => Number.isFinite(v)
    ? (porcentaje ? `${(100*v).toFixed(2)}%` : v.toFixed(4)) : 'No disponible';
/** Reemplaza las tarjetas de métricas con las etiquetas y valores recibidos. */
function tarjetas(id, filas) {
    const nodo = document.getElementById(id);
    nodo.replaceChildren();
    for (const [titulo, valor] of filas) {
        const card = document.createElement('div'); card.className = 'metric-card';
        const label = document.createElement('div'); label.className = 'metric-label'; label.textContent = titulo;
        const num = document.createElement('div'); num.className = 'metric-value'; num.textContent = valor;
        card.append(label, num); nodo.append(card);
    }
}
/** Agrega una tabla con título, encabezados y filas al panel de evaluación. */
function tabla(nodo, titulo, columnas, filas) {
    const h = document.createElement('h4'); h.textContent = titulo;
    const wrapper = document.createElement('div'); wrapper.className = 'table-scroll';
    const t = document.createElement('table'); const head = t.createTHead().insertRow();
    for (const nombre of columnas) { const th = document.createElement('th'); th.scope='col'; th.textContent=nombre; head.append(th); }
    const body = t.createTBody();
    for (const fila of filas) { const tr = body.insertRow(); for (const v of fila) tr.insertCell().textContent = v; }
    wrapper.append(t); nodo.append(h,wrapper);
}
// SVG local: sin CDN ni dependencias. Las tablas conservan los valores exactos.
/** Grafica la precisión, la exhaustividad y el MRR del RAG para cada valor de k. */
function graficoRag(nodo, datos, tipo) {
    const filas = Object.entries(datos || {}).sort((a,b) => Number(a[0])-Number(b[0]));
    if (!filas.length) return;
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 640 260');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Precision, Recall y MRR por k del RAG ' + tipo);
    svg.classList.add('rag-chart');
    /** Crea y agrega al gráfico un elemento SVG con sus atributos y texto opcional. */
    function elemento(tag, attrs, texto) {
        const el = document.createElementNS(ns, tag);
        for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
        if (texto !== undefined) el.textContent = texto;
        svg.append(el); return el;
    }
    /** Ubica horizontalmente cada valor de k y centra un punto único. */
    const x = i => filas.length === 1 ? 335 : 55 + i * 560/(filas.length-1);
    /** Convierte el valor de una métrica en una coordenada vertical del SVG. */
    const y = v => 215 - v*185;
    for (const v of [0,.25,.5,.75,1]) {
        elemento('line',{x1:55,x2:615,y1:y(v),y2:y(v),class:'chart-grid'});
        elemento('text',{x:45,y:y(v)+4,'text-anchor':'end'},v.toFixed(2));
    }
    filas.forEach(([k],i) => elemento('text',{x:x(i),y:237,'text-anchor':'middle'},k));
    elemento('text',{x:335,y:255,'text-anchor':'middle'},'k (documentos solicitados)');
    const leyenda = document.createElement('div'); leyenda.className='chart-legend';
    for (const [campo,nombre,clase] of [['precision_media','Precision@k','precision'],['recall_medio','Recall@k','recall'],['mrr','MRR@k','mrr']]) {
        let path = '', continua = false;
        filas.forEach(([,m],i) => {
            const v=m[campo];
            if (!Number.isFinite(v)) { continua=false; return; }
            path += `${continua?'L':'M'} ${x(i)} ${y(v)} `; continua=true;
        });
        elemento('path',{d:path,class:'chart-line '+clase});
        filas.forEach(([,m],i) => { if(Number.isFinite(m[campo])) elemento('circle',{cx:x(i),cy:y(m[campo]),r:4,class:'chart-point '+clase}); });
        const item=document.createElement('span'); item.className='legend-item '+clase; item.textContent=nombre; leyenda.append(item);
    }
    nodo.append(leyenda,svg);
}
/** Actualiza el panel con las métricas agregadas del clasificador, el RAG, el agente y el LLM. */
function mostrarEvaluacion(datos) {
    const ml=datos.ml || {}, a=datos.agente || {}, g=datos.generacion || {};
    tarjetas('metricas-ml-global', Object.entries({accuracy:'Accuracy',precision:'Precision',recall:'Recall',specificity:'Specificity',f1:'F1-score',roc_auc:'ROC-AUC'}).map(([k,v])=>[v,formato(ml[k],true)]));
    document.querySelector('#detalle-ml').textContent = Number.isInteger(ml.n_test) ? `Entrenamiento: ${ml.n_train} · Test: ${ml.n_test} · Matriz de confusión (TN, FP / FN, TP): ${JSON.stringify(ml.matriz_confusion)}` : 'Sin evaluación del clasificador.';
    tarjetas('metricas-agente',[['TSR automático',formato(a.tsr_automatico,true)],['Cumplimiento',formato(a.tasa_verificaciones,true)],['Casos aprobados',Number.isInteger(a.casos_ejecutados) && Number.isFinite(a.tsr_automatico) ? `${Math.round(a.tsr_automatico*a.casos_ejecutados)}/${a.casos_ejecutados}` : 'No disponible']]);
    document.querySelector('#detalle-agente').textContent = Number.isInteger(a.casos_ejecutados) ? `Casos ejecutados: ${a.casos_ejecutados}/${a.casos_planificados}` : 'Sin benchmark del agente.';
    const barra=document.querySelector('#tsr-bar'); barra.hidden=!Number.isFinite(a.tsr_automatico); barra.value=a.tsr_automatico ?? 0;
    const rag=document.querySelector('#metricas-rag'); rag.replaceChildren();
    for (const tipo of ['clinico','documental']) {
        const r=datos.rag?.metricas_globales?.[tipo];
        if (!r) { const p=document.createElement('p');p.textContent=`RAG ${tipo}: sin resultados.`;rag.append(p);continue; }
        const bloque=document.createElement('div'); bloque.className='rag-block'; rag.append(bloque);
        tabla(bloque, `RAG ${tipo} · ${r.casos_con_referencias_evaluados}/${r.casos} consultas con referencias · ${r.errores} errores`, ['k','Precision@k','Recall@k','MRR@k'], Object.entries(r.por_k||{}).map(([k,m])=>[k,formato(m.precision_media),formato(m.recall_medio),formato(m.mrr)]));
        graficoRag(bloque,r.por_k,tipo);
    }
    const esquemas=Object.values(g.por_esquema || {});
    const llamadas=esquemas.reduce((s,m)=>s+m.llamadas,0);
    const validas=esquemas.reduce((s,m)=>s+m.salidas_validas,0);
    tarjetas('metricas-llm',[['Exactitud de estados clínicos',formato(g.exactitud_estados_lector,true)],['Formato válido global',formato(llamadas ? validas/llamadas : null,true)],['Llamadas al LLM',llamadas || 'No disponible']]);
    const llm=document.querySelector('#detalle-llm');llm.replaceChildren();
    const filas=Object.entries(g.por_esquema||{}).map(([k,m])=>[k,m.llamadas,m.salidas_validas,formato(m.tasa_formato_valido,true),formato(m.segundos_medios)]);
    if(filas.length) tabla(llm,'Generación por tarea',['Tarea','Llamadas','Válidas','Formato válido','Segundos medios'],filas);
    const revision=Object.entries(g.revision_manual||{}).map(([k,m])=>[k,`${m.revisadas}/${m.total}`,formato(m.score_manual,true)]);
    if(revision.length) tabla(llm,'Revisión semántica manual',['Tarea','Revisadas','Puntaje'],revision);
    else { const p=document.createElement('p');p.textContent='Revisión semántica pendiente o no importada al informe.';llm.append(p); }
    const c=datos.configuracion||{};
    document.querySelector('#config-evaluacion').textContent = `Clasificador: ${datos.modelo_actual || '—'} · LLM del reporte: ${c.llm || '—'} · Embeddings: ${c.embedding || '—'} · Fecha del archivo: ${datos.fecha_reporte || '—'}`;
    estadoEval.textContent = datos.estado_reporte === 'finalizado' ? 'Último benchmark completo disponible.' : 'No hay benchmark completo compatible. Se muestran las métricas de ML disponibles.';
}
/** Consulta las métricas vigentes al servidor y actualiza el panel. */
async function cargarEvaluacion() {
    const respuesta=await fetch('/api/evaluacion',{cache:'no-store'});
    const datos=await respuesta.json(); if(!respuesta.ok) throw new Error(datos.error||'Error al consultar evaluación.');
    mostrarEvaluacion(datos);
}
// Recarga las métricas al pulsar Actualizar y muestra los errores de consulta.
botonActualizar.addEventListener('click',async()=>{try{await cargarEvaluacion();}catch(e){estadoEval.textContent=e.message;}});
// Solicita el benchmark completo y recarga el panel al finalizar.
botonEval.addEventListener('click',async()=>{
    if(!confirm('¿Ejecutar el benchmark completo con los casos simulados? Puede tardar y usa Ollama.')) return;
    botonEval.disabled=true;botonActualizar.disabled=true;
    estadoEval.textContent='Ejecutando benchmark completo… No cierres esta página.';
    const reloj=document.querySelector('#tiempo-evaluacion');
    const inicio=Date.now(); reloj.hidden=false;
    /** Muestra el tiempo transcurrido desde que se inició el benchmark. */
    const actualizarReloj=()=>{const s=Math.floor((Date.now()-inicio)/1000); reloj.textContent=`Tiempo transcurrido: ${Math.floor(s/60)} min ${s%60} s. El servidor no informa progreso por caso.`;};
    actualizarReloj(); const timer=setInterval(actualizarReloj,1000);
    try {
        const respuesta=await fetch('/api/evaluacion/ejecutar',{method:'POST'});
        const datos=await respuesta.json();if(!respuesta.ok)throw new Error(datos.error||'Error de evaluación.');
        await cargarEvaluacion();
    } catch(e){estadoEval.textContent=e.message;} finally{clearInterval(timer); reloj.hidden=true; botonEval.disabled=false;botonActualizar.disabled=false;}
});
cargarEvaluacion().catch(e=>{estadoEval.textContent=e.message;});
