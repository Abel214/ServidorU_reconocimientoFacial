/* app.js — lógica de la web estática (vanilla JS, sin frameworks).
 *
 * Reglas de negocio (ver PRODUCT.md y config.json):
 *  - La inferencia está PRECALCULADA en data/predictions/*.json; aquí solo se lee.
 *  - La precisión mostrada es SIEMPRE la "precisión reportada" guardada en el
 *    JSON (fuente de verdad, generada al exportar); nunca se recalcula con
 *    las 10 imágenes de Testing.
 *  - Aviso de generalización cuando dataset.condicion !== checkpoint.condicion.
 *  - Las combinaciones sin checkpoint van deshabilitadas con la nota
 *    "sin checkpoint entrenado para esta condición" (21 combinaciones).
 *  - nota_extra (experimentos extra con Adam de Shuffle) se muestra solo como
 *    nota informativa; nunca se usan como checkpoints.
 */
"use strict";

const $ = (id) => document.getElementById(id);

const selConjunto = $("sel-conjunto");
const selSujeto = $("sel-sujeto");
const selModelo = $("sel-modelo");
const selExperimento = $("sel-experimento");
const notaExperimento = $("nota-experimento");
const estadoCarga = $("estado-carga");
const avisoGeneralizacion = $("aviso-generalizacion");
const resultado = $("resultado");

let CFG = null;

/* Caché de JSON de checkpoints (carga perezosa: solo el que se necesita) */
const cacheCheckpoints = new Map();

/* slug de checkpoint → nombre de fichero; espejo EXACTO del orden de
 * reemplazos de _slug() en scripts/export_predictions.py — mantener juntos. */
function slugCheckpoint(nombre) {
  const mapa = [
    ["ORL original (Shuffle)", "orl_shuffle"],
    ["ORL original (Ghost)", "orl_ghost"],
    ["ORL original", "orl"],
    ["CLAHE x", "clahe"], ["SR x", "sr"], ["LE x", "le"],
    [" (CE)", "_ce"], [" (ArcFace)", "_arcface"], [" (noDFC)", "_nodfc"],
    [" (Shuffle CE)", "_shuffle_ce"], [" (Shuffle ArcFace)", "_shuffle_arcface"],
    [" (Ghost CE)", "_ghost_ce"], [" (Ghost ArcFace)", "_ghost_arcface"],
    [" (Ghost noDFC)", "_ghost_nodfc"],
  ];
  let out = nombre;
  for (const [a, b] of mapa) out = out.split(a).join(b);
  return out;
}

async function cargarCheckpoint(slug) {
  if (cacheCheckpoints.has(slug)) return cacheCheckpoints.get(slug);
  const promesa = fetch(`data/predictions/${slug}.json`, { cache: "force-cache" })
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status} al leer data/predictions/${slug}.json`);
      return r.json();
    });
  promesa.catch(() => cacheCheckpoints.delete(slug)); // permitir reintento
  cacheCheckpoints.set(slug, promesa);
  return promesa;
}

/* ------------------------------------------------------------------ */
/* Poblado de selects (pasos 1–3)                                      */
/* ------------------------------------------------------------------ */

function poblarConjunto() {
  limpiar(selConjunto);
  for (const [etiqueta, info] of Object.entries(CFG.datasets)) {
    const op = new Option(etiqueta, etiqueta);
    selConjunto.append(op);
  }
  selConjunto.disabled = false;
}

function poblarSujetos() {
  limpiar(selSujeto);
  const n = CFG.max_sujetos || 10;
  for (let i = 1; i <= n; i++) selSujeto.append(new Option(`s${i}`, `s${i}`));
  selSujeto.disabled = false;
}

function poblarModelos() {
  limpiar(selModelo);
  for (const nombre of Object.keys(CFG.modelos)) selModelo.append(new Option(nombre, nombre));
  selModelo.disabled = false;
}

/* Reconstruye el select de experimentos para (modelo, conjunto).
 * Un experimento se DESHABILITA si no existe checkpoint para el conjunto
 * elegido (Exp 2/3/4 solo cubren los conjuntos de "datasets_habilitados").
 * El Exp 1 (base ORL) está disponible en los 9 conjuntos: si el conjunto
 * difiere, la web solo mostrará el aviso de generalización (regla única). */
function poblarExperimentos() {
  limpiar(selExperimento);
  notaExperimento.textContent = "";
  selExperimento.disabled = false;

  const modelo = CFG.modelos[selModelo.value];
  const ds = CFG.datasets[selConjunto.value];
  let nDeshabilitados = 0;

  for (const [nombreExp, exp] of Object.entries(modelo)) {
    let ck = null;
    let acc = null;
    let notaExtra = null;
    let notaDivergencia = null;

    if (exp.todas_9) {
      ck = exp.checkpoint;
      acc = exp.accuracy;
    } else {
      const info = (exp.checkpoints || {})[selConjunto.value];
      if (info) {
        ck = info.checkpoint;
        acc = info.accuracy;
        notaExtra = info.nota_extra || null;
        notaDivergencia = info.nota_divergencia || null;
      }
    }

    const op = new Option(nombreExp, nombreExp);
    if (ck) {
      Object.assign(op.dataset, {
        ck, acc,
        condicionExp: exp.condicion,
        notaExtra: notaExtra || "",
        notaDivergencia: notaDivergencia || "",
      });
    } else {
      op.disabled = true;
      op.textContent = `${nombreExp} — ${CFG.nota_sin_checkpoint}`;
      nDeshabilitados++;
    }
    selExperimento.append(op);
  }

  const nTotal = selExperimento.options.length - 1; // sin el placeholder
  notaExperimento.textContent = nDeshabilitados
    ? `${nDeshabilitados} de ${nTotal} experimentos sin checkpoint para este conjunto.`
    : "";
}

function limpiar(sel) {
  sel.innerHTML = "";
  sel.append(new Option(CFGTextoVacio(sel.id), ""));
}

function CFGTextoVacio(id) {
  switch (id) {
    case "sel-conjunto": return "Elige un conjunto de prueba";
    case "sel-sujeto": return "Elige un sujeto";
    case "sel-modelo": return "Elige un modelo";
    case "sel-experimento": return "Elige un experimento";
    default: return "—";
  }
}

/* ¿Falta algo por elegir? Además, tras un cambio borra el resultado viejo
 * mientras no esté de nuevo el flujo completo. */
function flujoCompleto() {
  return Boolean(selConjunto.value && selSujeto.value && selModelo.value && selExperimento.value
    && !selExperimento.selectedOptions[0].disabled);
}

function limpiarResultado() {
  avisoGeneralizacion.hidden = true;
  resultado.replaceChildren(docAviso("Aún no hay resultado: completa los pasos 1–3.", "apoyo"));
}

function docAviso(texto, clase) {
  const p = document.createElement("p");
  p.textContent = texto;
  if (clase) p.className = clase;
  return p;
}

/* ------------------------------------------------------------------ */
/* Evaluación (paso 4)                                                 */
/* ------------------------------------------------------------------ */

let tokenEval = 0; // evita renderizar respuestas llegadas fuera de orden

async function evaluar() {
  const miToken = ++tokenEval;
  const etiquetaDs = selConjunto.value;
  const sujeto = selSujeto.value;
  const ds = CFG.datasets[etiquetaDs];
  const opExp = selExperimento.selectedOptions[0];
  const ck = opExp.dataset.ck;

  estadoCarga.textContent = "Cargando predicciones precalculadas…";
  avisoGeneralizacion.hidden = true;
  resultado.replaceChildren();

  let doc;
  try {
    doc = await cargarCheckpoint(slugCheckpoint(ck));
  } catch (e) {
    if (miToken !== tokenEval) return;
    estadoCarga.textContent = "";
    resultado.append(docAviso(`No se pudo leer el JSON del checkpoint "${ck}": ${e.message}`, "error"));
    return;
  }
  if (miToken !== tokenEval) return;
  estadoCarga.textContent = "";

  const seccion = doc.datasets[etiquetaDs];
  const clave = seccion && Object.keys(seccion).find((k) => k.split("/")[0] === sujeto);
  if (!seccion || !clave) {
    resultado.append(docAviso(
      `No hay predicción precalculada para ${sujeto} en "${etiquetaDs}" con el checkpoint "${ck}".`,
      "error"));
    return;
  }

  const pred = seccion[clave];
  const correcto = pred.top1 === sujeto; // comparación directa sujeto real vs Top-1
  const bajaConfianza = pred.conf < CFG.umbral_confianza;

  // Aviso de generalización (regla única): condición del conjunto ≠ condición
  // en la que el checkpoint fue entrenado. Conjuntos "Degradada" tienen
  // condicion null → siempre avisan.
  const condicionCheckpoint = opExp.dataset.condicionExp === "segun_conjunto"
    ? ds.condicion
    : opExp.dataset.condicionExp;
  if (ds.condicion !== condicionCheckpoint) {
    avisoGeneralizacion.textContent = `Aviso: ${CFG.aviso_generalizacion} ` +
      `(el checkpoint "${ck}" fue entrenado en la condición ${opExp.dataset.condicionExp === "segun_conjunto" ? "de este tipo de conjunto" : opExp.dataset.condicionExp}).`;
    avisoGeneralizacion.hidden = false;
  }

  /* --- imagen de Testing (única por sujeto) --- */
  const img = document.createElement("img");
  img.alt = `Imagen de Testing de ${sujeto} (${etiquetaDs})`;
  img.src = encodeURI(`img/${ds.img_dir}/${clave}`);

  /* --- tabla de reporte --- */
  const tabla = document.createElement("table");
  tabla.className = "tabla-reporte";
  tabla.append(
    filaReporte("Sujeto real", sujeto),
    filaReporte("Predicción Top-1",
      correcto ? "✓ correcto." : "✗ incorrecto.",
      correcto ? "ok" : "mal",
      `El modelo predice que el sujeto es: ${pred.top1}`),
    filaReporte("Confianza", `${pred.conf} %` +
      (bajaConfianza ? ` — predicción poco fiable (< ${CFG.umbral_confianza} %)` : "")),
    filaReporte("Precisión reportada (referencia, no recalculada)", doc.accuracy),
    filaReporte("Checkpoint", ck),
  );

  /* --- Top-5 con barras HTML/CSS --- */
  const lista = document.createElement("ol");
  lista.className = "top5";
  pred.top5.forEach(([sujetoPred, prob], i) => {
    const li = document.createElement("li");
    const etiqueta = document.createElement("span");
    etiqueta.textContent = sujetoPred;
    const barra = document.createElement("span");
    barra.className = "barra";
    const relleno = document.createElement("span");
    relleno.className = "barra-relleno";
    relleno.style.width = `${Math.min(100, prob)}%`;
    barra.append(relleno);
    const probTxt = document.createElement("span");
    probTxt.className = "top5-prob";
    probTxt.textContent = `${prob} %`;
    li.append(etiqueta, barra, probTxt);
    lista.append(li);
  });

  const col = document.createElement("div");
  col.append(
    document.createElement("hr"),
    lineaSecundaria("Categorías Top-5:"),
    lista,
  );

  /* --- notas informativas --- */
  if (opExp.dataset.notaExtra) {
    col.append(notaInformativa(
      `Nota informativa (experimento extra con optimizador Adam, NO usado como checkpoint): ${opExp.dataset.notaExtra}`));
  }
  if (opExp.dataset.notaDivergencia) {
    col.append(notaInformativa(`Nota: ${opExp.dataset.notaDivergencia}`));
  }

  const marco = document.createElement("div");
  marco.className = "marco-resultado";
  marco.append(img, col);

  resultado.append(marco);
  resultado.append(document.createElement("hr"));
  resultado.append(tabla);
}

function filaReporte(etiqueta, valor, clase, sufijo) {
  const tr = document.createElement("tr");
  const th = document.createElement("th");
  th.scope = "row";
  th.textContent = etiqueta;
  const td = document.createElement("td");
  if (clase) {
    const span = document.createElement("span");
    span.className = clase;
    span.textContent = valor;
    td.append(span);
    if (sufijo) td.append(document.createTextNode(` ${sufijo}`));
  } else {
    td.textContent = valor;
  }
  tr.append(th, td);
  return tr;
}

function lineaSecundaria(texto) {
  const p = document.createElement("p");
  p.className = "apoyo";
  p.textContent = texto;
  return p;
}

function notaInformativa(texto) {
  const p = document.createElement("p");
  p.className = "nota";
  p.textContent = texto;
  return p;
}

/* ------------------------------------------------------------------ */
/* Arranque                                                            */
/* ------------------------------------------------------------------ */

async function iniciar() {
  try {
    CFG = await (await fetch("data/config.json")).json();
  } catch (e) {
    estadoCarga.textContent = "";
    resultado.replaceChildren(docAviso(
      `No se pudo cargar data/config.json (${e.message}). ¿Sirves la web con un servidor (p. ej. python -m http.server)?`, "error"));
    return;
  }

  selConjunto.addEventListener("change", () => {
    limpiar(selSujeto); poblarSujetos();
    selModelo.disabled = true;
    selExperimento.disabled = true;
    limpiarResultado();
    evaluarSiCompleto();
  });
  selSujeto.addEventListener("change", () => {
    poblarModelos();
    selExperimento.disabled = true;
    limpiarResultado();
    evaluarSiCompleto();
  });
  selModelo.addEventListener("change", () => {
    poblarExperimentos();
    limpiarResultado();
    evaluarSiCompleto();
  });
  selExperimento.addEventListener("change", () => {
    limpiarResultado();
    evaluarSiCompleto();
  });

  poblarConjunto();
}

/* Reevalúa solamente con el flujo completo; si la selección actual quedó
 * invalidada (p. ej., experimento deshabilitado tras cambiar de conjunto),
 * no evalúa y deja el panel de resultado en espera. */
function evaluarSiCompleto() {
  if (flujoCompleto()) evaluar();
}

iniciar();
